"""One command for the pending GPU-only questions (built for a shared T4).

  python bench/t4_confirm.py all                 # ~60-90 T4-minutes
  python bench/t4_confirm.py all --quick         # tiny shapes (CPU smoke test)
  python bench/t4_confirm.py all --dry-run       # list checks + estimated T4 minutes
  python bench/t4_confirm.py flag:ND_SINGLE_READ xla:cmdbuf disco   # pick checks
  python bench/t4_confirm.py list

Each check runs in its own subprocess with a timeout (one failure never kills the rest),
prints one `PASS|FAIL|INFO|SKIP <check>: ...` line, and appends one JSON record (device,
jax/jaxlib/gymnax versions, git commit, result) to reports/t4_confirm.jsonl (--out).
Every child gets XLA_PYTHON_CLIENT_MEM_FRACTION<=0.1 and PREALLOCATE=false (shared GPU).

Checks whose feature is not in the tree yet report SKIP.  Knobs (env vars):
  T4C_FLAG_SHAPES   "B:slots,..."   flag A/B shapes (default 24:1024,64:1024,256:1024,24:512,64:512,256:512)
  T4C_ALTERNATIONS  flag A/B alternations (default 20)
  T4C_PROJ_DIM      proj_dim passed to initial_memory for ND_PROJ_READ (default 34 = rank+2;
                    PROJ_READ is a silent no-op unless proj_dim == rank + 2)
  T4C_UNROLL_VALUES "a,b" scan-unroll values to A/B when an ND_*UNROLL* knob exists (default 1,4)
  T4C_AUTOTUNE_LEVEL autotune level to A/B vs the default (default 0)
  T4C_DISCO_NEW_KW  JSON kwargs selecting the new generation engine for the bitwise trace check
                    (default {"exact_engine": false}: default engine vs the legacy engine)
  T4C_PROD_GYMNAX   gymnax version prefix production ran (default "1.")
  T4C_BRAX_ENV      brax env for physics tps (default halfcheetah)
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata as md
import inspect
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "bench")
FLAGS = ["ND_SINGLE_READ", "ND_GLUE_BLOCK", "ND_WK_FROM_QUERY", "ND_SIM_COLSCATTER",
         "ND_NOV_FROM_SIM", "ND_PROJ_READ"]
XLA = {  # name -> (XLA_FLAGS for the "B" side, est minutes)
    "cmdbuf": "--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL",
    "whiledb": "--xla_gpu_enable_while_loop_double_buffering=true",
    "lhs": "--xla_gpu_enable_latency_hiding_scheduler=true",
    "autotune": "--xla_gpu_autotune_level={lvl}",
}
# check -> (estimated T4 minutes, timeout minutes)
CHECKS = {"baseline": (6, 20)}
CHECKS.update({f"flag:{f}": (4, 15) for f in FLAGS})
CHECKS["flag:unroll"] = (4, 15)
CHECKS.update({f"xla:{k}": (5, 20) for k in XLA})
CHECKS.update({"disco": (12, 35), "fp16": (4, 15), "minatar": (3, 15), "exact_auc": (8, 30),
               "brax": (8, 25)})


def _out(status, summary, **data):
  """Worker -> orchestrator handoff: last stdout line."""
  print("T4C_RESULT " + json.dumps({"status": status, "summary": summary, "data": data}, default=float),
        flush=True)


def _qs(vals):
  vals = sorted(vals)
  q = statistics.quantiles(vals, n=4) if len(vals) >= 2 else [vals[0]] * 3
  return {"median": statistics.median(vals), "q1": q[0], "q3": q[2], "iqr": q[2] - q[0], "n": len(vals)}


def _shapes(quick):
  if quick:
    return [(8, 64)]
  spec = os.environ.get("T4C_FLAG_SHAPES", "24:1024,64:1024,256:1024,24:512,64:512,256:512")
  return [tuple(int(x) for x in s.split(":")) for s in spec.split(",")]


# ----------------------------------------------------------------------------- discrete A/B core
def _find_knob(pattern):
  """Return [(module, attr, line)] for module constants read from env vars matching `pattern`."""
  import importlib
  hits = []
  for dp, _, fs in os.walk(os.path.join(ROOT, "nanodisco")):
    if "legacy_rules" in dp:
      continue
    for f in fs:
      if not f.endswith(".py"):
        continue
      p = os.path.join(dp, f)
      for line in open(p, encoding="utf-8", errors="ignore"):
        m = re.match(r"^([A-Za-z_]\w*)\s*=.*environ\.get\(\s*[\"'](" + pattern + r")[\"']", line)
        if m:
          mod = os.path.relpath(p, ROOT)[:-3].replace(os.sep, ".")
          hits.append((importlib.import_module(mod), m.group(1), line.strip(), m.group(2)))
  return hits


def _build(batch, slots, mem_kw=None, inner_steps=4):
  """perf_gate.build_discrete at an arbitrary slot count / storage dtype (patched only while building)."""
  import perf_gate as g
  orig = g.rule_episodic.initial_memory
  g.rule_episodic.initial_memory = lambda *a, **k: orig(*a, **{**k, "slots": slots, **(mem_kw or {})})
  try:
    return g.build_discrete(batch=batch, inner_steps=inner_steps)
  finally:
    g.rule_episodic.initial_memory = orig


def _ab_discrete(variants, batch, slots, alternations, mem_kw=None):
  """variants: {name: (setup_fn, restore_fn, mem_kw)}.  Each traced+compiled with its setting,
  then timed alternately.  Returns per-variant tps stats, ratio stats (2nd/1st) and quality."""
  import jax
  import numpy as np
  import perf_gate as g
  built = {}
  for name, (setup, restore, mkw) in variants.items():
    setup()
    try:
      fn, (carry, rngs), ntr = _build(batch, slots, {**(mem_kw or {}), **(mkw or {})})
      out = jax.block_until_ready(fn(carry, rngs))  # trace + compile under this setting
    finally:
      restore()
    built[name] = (fn, carry, rngs, ntr, out)
  names = list(built)
  ts = {n: [] for n in names}
  for i in range(alternations):
    order = names if i % 2 == 0 else names[::-1]
    for n in order:
      fn, carry, rngs, ntr, _ = built[n]
      t0 = time.perf_counter()
      jax.block_until_ready(fn(carry, rngs))
      ts[n].append(time.perf_counter() - t0)
  a, b = names[0], names[1]
  ratio = [ta / tb for ta, tb in zip(ts[a], ts[b])]  # tps(b)/tps(a)
  va = np.nan_to_num(np.asarray(built[a][4][1], np.float64))
  vb = np.nan_to_num(np.asarray(built[b][4][1], np.float64))
  quality_ok = bool(g._close(vb, va))
  return {"batch": batch, "slots": slots,
          "tps": {n: _qs([built[n][3] / t for t in ts[n]]) for n in names},
          "speedup_b_over_a": _qs(ratio), "val_maxabs": float(np.max(np.abs(va - vb))) if va.size else 0.0,
          "quality": "ok" if quality_ok else "MISMATCH", "bitwise": bool(np.array_equal(va, vb))}


def _summ(rows, a, b):
  bad = [r for r in rows if r["quality"] != "ok"]
  parts = [f"B{r['batch']}/S{r['slots']} {r['speedup_b_over_a']['median']:.3f}x"
           f"(iqr {r['speedup_b_over_a']['iqr']:.3f})" for r in rows]
  return ("FAIL" if bad else "INFO"), f"{b} vs {a}: " + ", ".join(parts) + (" QUALITY MISMATCH" if bad else "")


# ----------------------------------------------------------------------------- workers
def w_baseline(a):
  # --quick: fingerprint at the baseline's own shapes, no timing (fingerprints are shape-specific)
  args = [sys.executable, os.path.join(BENCH, "perf_gate.py")] + (["--quality-only"] if a.quick else [])
  p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
  last = [l for l in p.stdout.splitlines() if l.startswith("PERF_GATE")]
  first = [l for l in p.stdout.splitlines() if l.startswith("ref_probe")]
  if not last:
    return _out("FAIL", "perf_gate produced no verdict", rc=p.returncode, stderr=p.stderr[-2000:])
  kv = dict(x.split("=", 1) for x in last[-1].split()[1:] if "=" in x)
  note = " (quality-only)" if a.quick else \
         " (baseline is a CPU record: speedups are cross-device, quality is the signal)"
  st = "PASS" if kv.get("verdict") == "PASS" else ("FAIL" if kv.get("verdict") == "FAIL" else "INFO")
  _out(st, last[-1] + note, perf_gate=kv, tps_line=first[-1] if first else "", rc=p.returncode)


def w_flag(a, flag):
  if flag == "unroll":
    hits = _find_knob(r"ND_\w*UNROLL\w*")
    if not hits:
      return _out("SKIP", "no ND_*UNROLL* env knob in nanodisco/ (scan unroll is hard-coded unroll=True "
                  "in runtime/meta_train/rule); add one to A/B it")
    va, vb = [int(x) for x in os.environ.get("T4C_UNROLL_VALUES", "1,4").split(",")]
  else:
    hits = _find_knob(re.escape(flag))
    if not hits:
      return _out("SKIP", f"{flag} not defined in this tree (patch not landed)")
    va, vb = False, True
  mem_kw = None
  if flag == "ND_PROJ_READ":
    from nanodisco import rule_episodic
    if "proj_dim" not in inspect.signature(rule_episodic.initial_memory).parameters:
      return _out("SKIP", "ND_PROJ_READ present but initial_memory has no proj_dim")
    mem_kw = {"proj_dim": int(os.environ.get("T4C_PROJ_DIM", "34"))}
  saved = [(m, at, getattr(m, at)) for m, at, _, _ in hits]

  def setter(v):
    return (lambda: [setattr(m, at, v) for m, at, _ in saved], lambda: [setattr(m, at, o) for m, at, o in saved])
  alt = 4 if a.quick else int(os.environ.get("T4C_ALTERNATIONS", "20"))
  rows = []
  for B, S in _shapes(a.quick):
    rows.append(_ab_discrete({f"{va}": (*setter(va), None), f"{vb}": (*setter(vb), None)}, B, S, alt, mem_kw))
    r = rows[-1]
    print(f"  B{B} S{S} speedup {r['speedup_b_over_a']['median']:.3f} iqr {r['speedup_b_over_a']['iqr']:.3f} "
          f"quality {r['quality']} bitwise {r['bitwise']}", file=sys.stderr, flush=True)
  st, s = _summ(rows, f"={va}", f"{hits[0][3]}={vb}")
  _out(st, s, knobs=[h[2] for h in hits], defaults={h[1]: o for (_, _, o), h in zip(saved, hits)},
       alternations=alt, rows=rows)


def w_xla(a, key):
  so = None
  try:
    import jaxlib
    libdir = os.path.dirname(jaxlib.__file__)
    so = [os.path.join(libdir, f) for f in os.listdir(libdir) if f.endswith(".so")]
  except Exception:
    pass
  flags = XLA[key].format(lvl=os.environ.get("T4C_AUTOTUNE_LEVEL", "0"))
  fname = flags.split("=")[0].lstrip("-").encode()
  if so is not None and not any(fname in open(p, "rb").read() for p in so):
    return _out("SKIP", f"{fname.decode()} not known to this jaxlib")
  plat = os.environ.get("JAX_PLATFORMS", "cpu")
  cmd = [sys.executable, os.path.join(BENCH, "perf_ab.py"), "--base", "HEAD", "--platform", plat,
         "--mem-fraction", os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1"), f"--xla-flags={flags}"]
  cmd += ["--rounds", "1", "--batches", "8", "--only", "discrete"] if a.quick else \
         ["--rounds", "3", "--batches", "64,512"]
  p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
  lines = [l for l in p.stdout.splitlines() if l.startswith("PERF_AB")]
  if p.returncode or not lines:
    return _out("FAIL", f"perf_ab rc={p.returncode}", flags=flags, stderr=p.stderr[-2000:], stdout=p.stdout[-1500:])
  bad = any("MISMATCH" in l for l in lines)
  note = "" if "cuda" in plat or "gpu" in plat else " [non-GPU: flag is a no-op here]"
  _out("FAIL" if bad else "INFO", f"{flags}: " + " | ".join(l[8:] for l in lines) + note, flags=flags,
       perf_ab=lines, note="base=HEAD without flag, cur=HEAD with flag; separate processes, interleaved")


def _disco_shape(quick):
  if quick:
    return dict(batch=4, scen_per_group=1, pop=4, inner_steps=5)
  return dict(batch=24, scen_per_group=3, pop=12, inner_steps=50)  # reduced production (24/6/24/50)


def _disco_run(quick, iters=3, **kw):
  import pickle
  from nanodisco import rule_episodic
  from nanodisco.discovery.blackbox_groups import cma_refine_groups
  d = pickle.load(open(os.path.join(ROOT, "artifacts/nanodisco_rule_v1.pkl"), "rb"))
  buf = io.StringIO()
  t0 = time.time()
  with contextlib.redirect_stdout(buf):
    res, hist = cma_refine_groups(rule_episodic, d["rule"], dict(d.get("memconfig", {"value_dim": 64, "slots": 512})),
                                  iters=iters, out_path=None, seed=0,
                                  pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1],
                                  **_disco_shape(quick), **kw)
  el = [float(m.group(1)) for m in re.finditer(r"elapsed ([\d.]+)", buf.getvalue())]
  sgen = (el[-1] - el[-2]) if len(el) >= 2 else float("nan")
  return {"hist": [float(x) for x in hist["hist"]], "elapsed": el, "s_per_gen": sgen,
          "total_s": time.time() - t0}, kw.get("trace")


def w_disco(a):
  import numpy as np
  from nanodisco.discovery.blackbox_groups import cma_refine_groups
  sig = inspect.signature(cma_refine_groups).parameters
  out, parts = {"shape": _disco_shape(a.quick)}, []
  base, _ = _disco_run(a.quick)
  out["base"] = base
  parts.append(f"s/gen {base['s_per_gen']:.2f}")
  status = "INFO"
  if "trace" in sig and os.environ.get("T4C_DISCO_NEW_KW", '{"exact_engine": false}'):
    new_kw = json.loads(os.environ.get("T4C_DISCO_NEW_KW", '{"exact_engine": false}'))
    ta, tb = [], []
    _disco_run(a.quick, trace=ta)
    rn, _ = _disco_run(a.quick, trace=tb, **new_kw)
    def _same(x, y):  # trace entries are dicts of arrays/scalars (or plain arrays)
      if isinstance(x, dict) or isinstance(y, dict):
        return isinstance(x, dict) and isinstance(y, dict) and x.keys() == y.keys() and all(_same(x[k], y[k]) for k in x)
      if x is None or y is None:
        return x is None and y is None
      return np.array_equal(np.asarray(x), np.asarray(y))
    eq = len(ta) == len(tb) and all(_same(x, y) for x, y in zip(ta, tb))
    dh = float(np.max(np.abs(np.asarray(rn["hist"]) - np.asarray(base["hist"])))) if len(rn["hist"]) == len(base["hist"]) else float("inf")
    out["bitwise"] = {"equal": bool(eq), "new_kw": new_kw, "len": [len(ta), len(tb)], "new_s_per_gen": rn["s_per_gen"],
                      "maxabs_hist": dh}
    # P1a engine: bitwise without a core subspace / train_keys subset, rounding-class (<=1e-6) otherwise
    parts.append(f"default-vs-{new_kw} {'BITWISE' if eq else f'rounding maxabs hist {dh:.2e}'}")
    status = "PASS" if (eq or dh <= 1e-6) else "FAIL"
  else:
    out["bitwise"] = "SKIP: needs trace= kwarg and T4C_DISCO_NEW_KW" + ("" if "trace" in sig else " (no trace kwarg)")
    parts.append("bitwise SKIP")
  if "batch_val_evals" in sig:
    bv, _ = _disco_run(a.quick, batch_val_evals=True)
    d = float(np.max(np.abs(np.asarray(bv["hist"]) - np.asarray(base["hist"]))))
    out["batch_val_evals"] = {"maxabs_hist": d, "s_per_gen": bv["s_per_gen"]}
    parts.append(f"batch_val_evals maxabs {d:.2e}, s/gen {bv['s_per_gen']:.2f}")
  else:
    out["batch_val_evals"] = "SKIP: kwarg absent"
    parts.append("batch_val_evals SKIP")
  _out(status, "; ".join(parts), **out)


def w_fp16(a):
  import jax.numpy as jnp
  from nanodisco import rule_episodic
  if "storage_dtype" not in inspect.signature(rule_episodic.initial_memory).parameters:
    return _out("SKIP", "initial_memory has no storage_dtype")
  noop = (lambda: None, lambda: None)
  alt = 4 if a.quick else int(os.environ.get("T4C_ALTERNATIONS", "20"))
  shapes = [(8, 64)] if a.quick else [(64, 1024), (256, 1024)]
  rows = [_ab_discrete({"f32": (*noop, {"storage_dtype": jnp.float32}),
                        "f16": (*noop, {"storage_dtype": jnp.float16})}, B, S, alt) for B, S in shapes]
  st, s = _summ(rows, "f32 slots", "f16 slots")
  gemm = _find_knob(r"ND_\w*(?:FP16|HALF|BF16)\w*")
  gem_rows = []
  for m, at, line, name in gemm:
    o = getattr(m, at)
    gem_rows += [_ab_discrete({"off": (lambda: setattr(m, at, False), lambda: setattr(m, at, o), None),
                               "on": (lambda: setattr(m, at, True), lambda: setattr(m, at, o), None)}, B, S, alt)
                 for B, S in shapes]
    st2, s2 = _summ(gem_rows[-len(shapes):], f"{name}=0", "=1")
    s += f"; {s2}"
    st = "FAIL" if "FAIL" in (st, st2) else st
  if not gemm:
    s += "; fp16 GEMMs SKIP (no ND_*FP16/HALF/BF16 knob)"
  _out(st, s, rows=rows, gemm_rows=gem_rows)


def w_minatar(a):
  gv = md.version("gymnax")
  prod = os.environ.get("T4C_PROD_GYMNAX", "1.")
  match = gv.startswith(prod)
  print(f"gymnax installed {gv}; production reference {prod}*; match={match}", file=sys.stderr)
  fast, chk = os.path.join(ROOT, "nanodisco/minatar_fast.py"), os.path.join(BENCH, "minatar_fast_check.py")
  if not os.path.exists(fast) or not os.path.exists(chk):
    return _out("SKIP", f"no nanodisco/minatar_fast.py or bench/minatar_fast_check.py (gymnax {gv})", gymnax=gv)
  env = dict(os.environ, T4C_GYMNAX_MATCH="1" if match else "0", T4C_GYMNAX_VERSION=gv)
  p = subprocess.run([sys.executable, chk] + (["--quick"] if a.quick else []), cwd=ROOT, env=env,
                     capture_output=True, text=True)
  lines = p.stdout.splitlines()
  si = [l for l in lines if "spaceinvaders" in l.lower()]
  si_claim = any("exact" in l.lower() and "not" not in l.lower() for l in si)
  si_verdict = ("exact (gymnax matches production)" if si_claim and match else
                f"NOT VERIFIED: gymnax {gv} != production {prod}* (SpaceInvaders differs 0.0.9 vs 1.1.0)"
                if not match else "see output")
  st = "FAIL" if p.returncode else ("PASS" if match else "INFO")
  _out(st, f"rc={p.returncode} gymnax={gv} SpaceInvaders: {si_verdict}", gymnax=gv, prod_ref=prod,
       version_match=match, spaceinvaders=si_verdict, tail=lines[-25:], stderr=p.stderr[-1500:])


def w_gen_time(a):  # helper: one-generation group fitness timing under the current ND_FITNESS
  r, _ = _disco_run(a.quick, iters=3)
  _out("INFO", f"s/gen {r['s_per_gen']:.3f}", **r)


def w_exact_auc(a):
  src = "".join(open(os.path.join(dp, f), errors="ignore").read()
                for dp, _, fs in os.walk(os.path.join(ROOT, "nanodisco")) for f in fs if f.endswith(".py"))
  if "exact_auc" not in src or "ND_FITNESS" not in src:
    return _out("SKIP", "ND_FITNESS=exact_auc not supported in this tree")
  res = {}
  for mode in ("prod", "exact_auc"):
    env = dict(os.environ, ND_FITNESS=mode)
    p = subprocess.run([sys.executable, __file__, "_worker", "_gen_time"] + (["--quick"] if a.quick else []),
                       cwd=ROOT, env=env, capture_output=True, text=True)
    r = [l for l in p.stdout.splitlines() if l.startswith("T4C_RESULT ")]
    if not r:
      return _out("FAIL", f"ND_FITNESS={mode} run failed rc={p.returncode}", stderr=p.stderr[-2000:])
    res[mode] = json.loads(r[-1][11:])["data"]
  ratio = res["exact_auc"]["s_per_gen"] / res["prod"]["s_per_gen"]
  _out("INFO", f"s/gen prod {res['prod']['s_per_gen']:.2f} exact_auc {res['exact_auc']['s_per_gen']:.2f} "
       f"cost {ratio:.2f}x", ratio=ratio, **{k: {"s_per_gen": v["s_per_gen"], "hist": v["hist"]} for k, v in res.items()})


def w_brax(a):
  import functools
  import jax
  import jax.numpy as jnp
  from brax import envs as be
  name = os.environ.get("T4C_BRAX_ENV", "halfcheetah")
  Bs, steps = ([8], 10) if a.quick else ([512, 1024, 2048, 4096], 100)
  rows, parts = [], []
  for backend in ("spring", "generalized"):
    for B in Bs:
      try:
        env = be.create(name, batch_size=B, backend=backend)
        st0 = jax.jit(env.reset)(jax.random.PRNGKey(0))
        act = jnp.zeros((B, env.action_size))

        @jax.jit
        def roll(s, env=env, act=act):
          return jax.lax.scan(lambda c, _: (env.step(c, act), None), s, None, length=steps)[0]
        jax.block_until_ready(roll(st0))
        ts = []
        for _ in range(3):
          t0 = time.perf_counter()
          jax.block_until_ready(roll(st0))
          ts.append(time.perf_counter() - t0)
        rows.append({"backend": backend, "B": B, "tps": B * steps / min(ts)})
        parts.append(f"{backend[:3]}@{B} {rows[-1]['tps']:.3g}")
      except Exception as e:  # noqa: BLE001
        rows.append({"backend": backend, "B": B, "error": repr(e)[:300]})
        parts.append(f"{backend[:3]}@{B} ERR")
  # end-to-end cont inner loop: perf_gate's continuous workload with the brax env swapped in
  e2e = {}
  try:
    import perf_gate as g
    from nanodisco import contenvs
    eB = 4 if a.quick else 256
    for backend in ("spring", "generalized"):
      orig_c, orig_m = be.create, g.contmdps.make_env
      be.create = functools.partial(orig_c, backend=backend)
      g.contmdps.make_env = lambda kind, batch, horizon=20, **_: contenvs.make_env(name, batch, horizon=horizon)
      try:
        fn, args_, ntr = g.build_continuous("cbandit", batch=eB, inner_steps=2 if a.quick else 6)
        jax.block_until_ready(fn(*args_))
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args_))
        e2e[backend] = ntr / (time.perf_counter() - t0)
      finally:
        be.create, g.contmdps.make_env = orig_c, orig_m
    parts.append("e2e cont " + " ".join(f"{k[:3]} {v:.3g}" for k, v in e2e.items()))
  except Exception as e:  # noqa: BLE001
    e2e = {"error": repr(e)[:300]}
    parts.append("e2e SKIP(err)")
  bad = all("error" in r for r in rows)
  if bad and "geom_solmix" in rows[0]["error"]:
    parts.append(f"(brax {md.version('brax')} vs mujoco {md.version('mujoco')}: pip install 'mujoco<3.4' 'mujoco-mjx<3.4')")
  _out("FAIL" if bad else "INFO", f"{name} physics tps: " + ", ".join(parts), rows=rows, e2e=e2e, env=name)


WORKERS = {"baseline": w_baseline, "disco": w_disco, "fp16": w_fp16, "minatar": w_minatar,
           "exact_auc": w_exact_auc, "brax": w_brax, "_gen_time": w_gen_time}


def worker_main(argv):
  ap = argparse.ArgumentParser()
  ap.add_argument("check")
  ap.add_argument("--quick", action="store_true")
  a = ap.parse_args(argv)
  sys.path.insert(0, ROOT)
  sys.path.insert(0, BENCH)
  # persistent compile cache (ND_COMPILE_CACHE=0 opts out): the flag-off "A" side is the
  # same HLO in every flag worker; timings are post-warm-up, executables identical
  from perf_gate import _enable_compile_cache
  _enable_compile_cache()
  if a.check.startswith("flag:"):
    return w_flag(a, a.check[5:])
  if a.check.startswith("xla:"):
    return w_xla(a, a.check[4:])
  return WORKERS[a.check](a)


# ----------------------------------------------------------------------------- orchestrator
def _platform(req):
  if req != "auto":
    return req
  return "cuda" if shutil.which("nvidia-smi") and subprocess.run(
      ["nvidia-smi", "-L"], capture_output=True).returncode == 0 else "cpu"


def _meta(env):
  code = ("import jax,json;d=jax.devices()[0];print(json.dumps({'device':str(d),'device_kind':d.device_kind,"
          "'backend':jax.default_backend(),'jax':jax.__version__,'jaxlib':__import__('jaxlib').__version__}))")
  p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
  try:
    m = json.loads(p.stdout.strip().splitlines()[-1])
  except Exception:  # noqa: BLE001
    m = {"device": "unknown", "error": p.stderr[-500:]}
  g = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
  dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"],
                         capture_output=True, text=True).stdout.strip()
  m.update(git_commit=g, git_dirty=bool(dirty))
  for pkg in ("gymnax", "brax", "mujoco"):
    try:
      m[pkg] = md.version(pkg)
    except Exception:  # noqa: BLE001
      m[pkg] = None
  return m


def main():
  if len(sys.argv) > 1 and sys.argv[1] == "_worker":
    return worker_main(sys.argv[2:])
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("checks", nargs="+", help="'all', 'list', or check names (see 'list')")
  ap.add_argument("--quick", action="store_true", help="tiny shapes (CPU smoke test)")
  ap.add_argument("--dry-run", action="store_true")
  ap.add_argument("--out", default=os.path.join(ROOT, "reports", "t4_confirm.jsonl"))
  ap.add_argument("--platform", default="auto", help="auto|cuda|cpu (sets JAX_PLATFORMS for children)")
  ap.add_argument("--mem-fraction", type=float, default=0.1)
  ap.add_argument("--timeout-scale", type=float, default=1.0)
  a = ap.parse_args()
  if a.checks == ["list"] or a.dry_run:
    names = list(CHECKS) if "all" in a.checks or a.checks == ["list"] else a.checks
    tot = 0
    for n in names:
      est, to = CHECKS[n]
      tot += est
      print(f"{n:22s} est {est:3d} T4-min  timeout {to:3d} min")
    print(f"{'TOTAL':22s} est {tot:3d} T4-min ({len(names)} checks)")
    return 0
  names = list(CHECKS) if "all" in a.checks else a.checks
  unknown = [n for n in names if n not in CHECKS]
  if unknown:
    ap.error(f"unknown checks {unknown}; try 'list'")
  plat = _platform(a.platform)
  env = dict(os.environ, JAX_PLATFORMS=plat, XLA_PYTHON_CLIENT_PREALLOCATE="false",
             XLA_PYTHON_CLIENT_MEM_FRACTION=str(min(a.mem_fraction, 0.1)), PYTHONUNBUFFERED="1")
  meta = _meta(env)
  print(f"t4_confirm: {meta.get('device')} ({meta.get('device_kind')}) jax {meta.get('jax')} "
        f"gymnax {meta.get('gymnax')} commit {meta['git_commit'][:10]}{'+dirty' if meta['git_dirty'] else ''} "
        f"-> {a.out}", flush=True)
  os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
  counts = {}
  for n in names:
    est, to = CHECKS[n]
    to = (6 if a.quick else to) * 60 * a.timeout_scale
    t0 = time.time()
    cmd = [sys.executable, os.path.abspath(__file__), "_worker", n] + (["--quick"] if a.quick else [])
    try:
      p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=to)
      res = [l for l in p.stdout.splitlines() if l.startswith("T4C_RESULT ")]
      if res:
        r = json.loads(res[-1][11:])
      else:
        r = {"status": "FAIL", "summary": f"worker crashed rc={p.returncode}: "
             + (p.stderr.strip().splitlines() or ["?"])[-1][:200], "data": {"stderr": p.stderr[-3000:]}}
      r["data"]["log"] = p.stderr[-1500:] if r["status"] != "FAIL" else r["data"].get("stderr", p.stderr[-3000:])
    except subprocess.TimeoutExpired as e:
      err = e.stderr.decode(errors="ignore") if isinstance(e.stderr, bytes) else (e.stderr or "")
      r = {"status": "FAIL", "summary": f"timeout after {to / 60:.0f} min", "data": {"stderr": err[-2000:]}}
    wall = time.time() - t0
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "check": n, "status": r["status"],
           "summary": r["summary"], "wall_s": round(wall, 1), "est_t4_min": est, "quick": a.quick,
           "platform": plat, **{f"meta_{k}": v for k, v in meta.items()}, "data": r["data"]}
    with open(a.out, "a") as f:
      f.write(json.dumps(rec, default=float) + "\n")
    counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"{r['status']:4s} {n}: {r['summary']}  [{wall:.0f}s]", flush=True)
  print("T4_CONFIRM " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())), flush=True)
  return 1 if counts.get("FAIL") else 0


if __name__ == "__main__":
  sys.exit(main() or 0)
