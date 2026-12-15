"""Deterministic inner-loop fingerprint harness for the INT integration stack.

Usage:
  python fingerprint.py ROOT OUTDIR [--parts p1,p2,...] [--jobs N]
  python fingerprint.py --compare DIR_A DIR_B        # md5 equality + max-abs per array

Each part runs in its own subprocess (module globals such as rule_episodic.KEY_EMA
and jit caches stay isolated), imports nanodisco from ROOT, and writes
OUTDIR/<part>.npz (named arrays: float leaves cast to float32, ints kept) plus
OUTDIR/<part>.md5full (md5 of every full array) + <part>.json (aggregate md5). Large arrays
(>SAMPLE elements) are stored in the npz only as a strided subsample "S|name" (disk is tight).

Parts:
  disc_v1    evaluate.eval_discovered, perf_gate default rule (artifacts/nanodisco_rule_v1.pkl,
             rule_episodic, slots 512, module defaults), det/stoch/noisy x seeds 50001,50002,
             B16 K30: vals + final carry (params, opt, memory, env state ...)
  disc_v10   production path: KEY_EMA=True, ITER_READS=1, v10 artifact arch flags, slots 1024,
             fresh agent (fval_v4 recipe); det/stoch seed 50001, B16 K30
  disc_v9    same recipe with the v9 artifact (nov_gain: NOV_FROM_SIM path); det/noisy seed 50001
  pg         evaluate.eval_pg (v1 agent), det/stoch seed 50001, inner_steps 21
  groups     blackbox_groups.cma_refine_groups, adversarial, 2 groups (base16, fewact), B8 scen2
             pop4 K10 iters2: every population-program output (fits) + hist/best + final rules
  cma        blackbox_cma.cma_refine mixed=True, B8 scen2 pop4 K10 iters1: pop fits + hist + rule
  cont       perf_gate.build_continuous (cbandit, cmemory) B8 inner_steps 3 epochs 2:
             vals/losses + final (agent params, opt state, memory)
  phys       contenvs hopper B4 T25 random actions (default solver): obs/reward/done
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

SAMPLE = 16384
ALL_PARTS = ("disc_v1", "disc_v10", "disc_v9", "pg", "groups", "cma", "cont", "phys")
HERE = os.path.abspath(__file__)


# ----------------------------------------------------------------------------- helpers
def _flatten(prefix, tree, out):
  import numpy as np
  import jax
  leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
  for path, leaf in leaves:
    name = prefix + jax.tree_util.keystr(path)
    a = np.asarray(leaf)
    if a.dtype.kind == "f":
      a = a.astype(np.float32)
    out[name] = a


def _save(outdir, part, arrays, extra=None):
  import numpy as np
  os.makedirs(outdir, exist_ok=True)
  agg = hashlib.md5()
  lines = []
  store = {}
  for k in sorted(arrays):
    a = np.ascontiguousarray(arrays[k])
    h = hashlib.md5(a.tobytes() + str(a.shape).encode() + str(a.dtype).encode()).hexdigest()
    agg.update(k.encode() + h.encode())
    lines.append(f"{h}  {k}")
    # disk is tight: md5 covers the full array; the npz keeps a deterministic strided
    # subsample (<= SAMPLE elements) of large arrays for numeric (max-abs) comparison.
    flat = a.reshape(-1)
    if flat.size > SAMPLE:
      flat = flat[::-(-flat.size // SAMPLE)]
      store["S|" + k] = flat
    else:
      store[k] = a
  np.savez(os.path.join(outdir, part + ".npz"), **store)
  with open(os.path.join(outdir, part + ".md5full"), "w") as f:
    f.write("\n".join(lines) + "\n")
  info = {"part": part, "md5": agg.hexdigest(), "n_arrays": len(arrays)}
  if extra:
    info.update(extra)
  with open(os.path.join(outdir, part + ".json"), "w") as f:
    json.dump(info, f)
  print(f"FP {part} {agg.hexdigest()} n={len(arrays)}", flush=True)


def _fresh_agent(env, seed):
  import jax
  from nanodisco import agent as compact_agent
  return compact_agent.init_params(jax.random.PRNGKey(seed), env["obs_dim"], env["num_actions"],
                                   hidden=64, latent=8, rank=8, torso=(48,), key_dim=32,
                                   key_mode=3, key_center=0)


class _JaxProxy:
  """Stands in for the `jax` module inside a driver module: jax.jit outputs are recorded."""

  def __init__(self, rec):
    import jax
    self._jax = jax
    self._rec = rec

  def __getattr__(self, name):
    return getattr(self._jax, name)

  def jit(self, f, *a, **k):
    jf = self._jax.jit(f, *a, **k)
    rec = self._rec

    def wrapped(*args, **kw):
      out = jf(*args, **kw)
      rec.append(out)
      return out
    return wrapped


# ----------------------------------------------------------------------------- parts
def part_disc_v1(outdir):
  import pickle
  import numpy as np
  import jax.numpy as jnp
  from nanodisco import rule_episodic, mdps
  from nanodisco.discovery.evaluate import make_env, eval_discovered
  d = pickle.load(open("artifacts/nanodisco_rule_v1.pkl", "rb"))
  rp, agent = d["rule"], d["agents"]["default"]
  mc = dict(d.get("memconfig", {"value_dim": 64, "slots": 512}))
  arrays = {}
  for kind in ("det", "stoch", "noisy"):
    for seed in (50001, 50002):
      env = make_env(kind, seed, batch=16)
      q, v = mdps.q_tables(env, gamma=0.99)
      mem = rule_episodic.initial_memory(memory=12, batch_size=16, key_dim=64,
                                         value_dim=mc.get("value_dim", 64), slots=mc.get("slots", 512))
      vals, finals = eval_discovered(rp, mem, agent, env, jnp.array(q), jnp.array(v), rule_episodic,
                                     inner_steps=30, seed=seed % 1000)
      arrays[f"{kind}{seed}/vals"] = np.asarray(vals, np.float32)
      _flatten(f"{kind}{seed}/final", finals, arrays)
  _save(outdir, "disc_v1", arrays)


def _disc_prod(outdir, part, art, cells):
  import pickle
  import numpy as np
  import jax.numpy as jnp
  from nanodisco import rule_episodic, mdps
  rule_episodic.KEY_EMA = True
  rule_episodic.ITER_READS = 1
  d = pickle.load(open(art, "rb"))
  rule_episodic.apply_artifact_arch(d)
  from nanodisco.discovery.evaluate import make_env, eval_discovered
  rp = d.get("best_rule") or d["rule"]
  mc = dict(d.get("memconfig", {"value_dim": 64, "slots": 1024}))
  arrays = {}
  for kind, seed in cells:
    env = make_env(kind, seed, batch=16)
    q, v = mdps.q_tables(env, gamma=0.99)
    agent = _fresh_agent(env, 100 + seed)
    mem = rule_episodic.initial_memory(memory=12, batch_size=16, key_dim=64,
                                       value_dim=mc.get("value_dim", 64), slots=mc.get("slots", 1024))
    vals, finals = eval_discovered(rp, mem, agent, env, jnp.array(q), jnp.array(v), rule_episodic,
                                   inner_steps=30, seed=seed % 1000)
    arrays[f"{kind}{seed}/vals"] = np.asarray(vals, np.float32)
    _flatten(f"{kind}{seed}/final", finals, arrays)
  _save(outdir, part, arrays)


def part_disc_v10(outdir):
  _disc_prod(outdir, "disc_v10", "artifacts/nanodisco_rule_v10.pkl", (("det", 50001), ("stoch", 50001)))


def part_disc_v9(outdir):
  _disc_prod(outdir, "disc_v9", "artifacts/nanodisco_rule_v9.pkl", (("det", 50001), ("noisy", 50001)))


def part_pg(outdir):
  import pickle
  import numpy as np
  import jax.numpy as jnp
  from nanodisco import mdps
  from nanodisco.discovery.evaluate import make_env, eval_pg
  d = pickle.load(open("artifacts/nanodisco_rule_v1.pkl", "rb"))
  agent = d["agents"]["default"]
  arrays = {}
  for kind in ("det", "stoch"):
    env = make_env(kind, 50001, batch=16)
    q, v = mdps.q_tables(env, gamma=0.99)
    arrays[f"{kind}/vals"] = np.asarray(eval_pg(agent, env, jnp.array(q), jnp.array(v), inner_steps=21,
                                                seed=1), np.float32)
  _save(outdir, "pg", arrays)


PI_PIECES = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]


def part_groups(outdir):
  import pickle
  import numpy as np
  from nanodisco import rule_episodic
  from nanodisco.envgroups import GROUP_CONFIGS
  import nanodisco.discovery.blackbox_groups as bg
  rec = []
  bg.jax = _JaxProxy(rec)
  d = pickle.load(open("artifacts/nanodisco_rule_v1.pkl", "rb"))
  groups = tuple(g for g in GROUP_CONFIGS if g["name"] in ("base16", "fewact"))
  pop = 4
  snap, hist = bg.cma_refine_groups(rule_episodic, d["rule"], {"value_dim": 64, "slots": 512},
                                    batch=8, scen_per_group=2, pop=pop, iters=2, groups=groups,
                                    inner_steps=10, pi_scale_pieces=PI_PIECES, adversarial=True,
                                    log=False, out_path=None)
  arrays = {}
  # population-program outputs (one per group per generation; same sequence in every
  # engine).  Single-member evals enter via hist/best (their count differs by engine).
  pops = [np.asarray(o) for o in rec if np.ndim(o) == 1 and np.shape(o)[0] == pop]
  for i, o in enumerate(pops):
    arrays[f"popfit{i:02d}"] = o.astype(np.float32)
  arrays["hist"] = np.asarray(hist["hist"], np.float64)
  arrays["best"] = np.asarray([hist["best"]], np.float64)
  _flatten("rule", snap["rule"], arrays)
  _flatten("best_rule", snap["best_rule"], arrays)
  _save(outdir, "groups", arrays, {"n_pop_calls": len(pops), "n_jit_calls": len(rec)})


def part_cma(outdir):
  import pickle
  import numpy as np
  from nanodisco import rule_episodic
  import nanodisco.discovery.blackbox_cma as bc
  rec = []
  bc.jax = _JaxProxy(rec)
  d = pickle.load(open("artifacts/nanodisco_rule_v1.pkl", "rb"))
  pop = 4
  snap, hist = bc.cma_refine(rule_episodic, d["rule"], d["agents"]["default"], {"value_dim": 64, "slots": 512},
                             batch=8, hidden=64, inner_steps=10, scen=2, pop=pop, iters=1, mixed=True,
                             pi_scale_pieces=PI_PIECES, log=False, out_path=None)
  arrays = {}
  pops = [np.asarray(o) for o in rec if np.ndim(o) == 1 and np.shape(o)[0] == pop]
  for i, o in enumerate(pops):
    arrays[f"popfit{i:02d}"] = o.astype(np.float32)
  arrays["hist"] = np.asarray(hist["hist"], np.float64)
  arrays["best"] = np.asarray([hist["best"]], np.float64)
  _flatten("rule", snap["rule"], arrays)
  _save(outdir, "cma", arrays, {"n_pop_calls": len(pops), "n_jit_calls": len(rec)})


def part_cont(outdir):
  import numpy as np
  sys.path.insert(0, os.path.join(os.getcwd(), "bench"))
  import perf_gate
  rp = perf_gate.load_cont_rule()
  arrays = {}
  for kind in ("cbandit", "cmemory"):
    scan, (ap, opt, mem), _ = perf_gate.build_continuous(kind, batch=8, inner_steps=3, epochs=2, rp=rp)
    final, (vals, losses) = scan(ap, opt, mem)
    arrays[f"{kind}/vals"] = np.asarray(vals, np.float32)
    arrays[f"{kind}/losses"] = np.asarray(losses, np.float32)
    _flatten(f"{kind}/final", final, arrays)
  _save(outdir, "cont", arrays)


def part_phys(outdir):
  import numpy as np
  import jax
  from nanodisco import contenvs
  env = contenvs.make_env("hopper", 4, horizon=20)
  acts = jax.random.uniform(jax.random.PRNGKey(1), (25, 4, env["act_dim"]), minval=-1, maxval=1)
  carry0, obs0 = jax.jit(env["reset"])(jax.random.PRNGKey(0))

  @jax.jit
  def roll(carry, acts):
    def f(c, a):
      c, o, r, dn = env["step"](None, c, a)
      return c, (o, r, dn)
    return jax.lax.scan(f, carry, acts)
  _, (o, r, dn) = roll(carry0, acts)
  arrays = {"obs0": np.asarray(obs0, np.float32), "obs": np.asarray(o, np.float32),
            "rew": np.asarray(r, np.float32), "done": np.asarray(dn, np.float32)}
  _save(outdir, "phys", arrays, {"NANODISCO_BRAX_LS": os.environ.get("NANODISCO_BRAX_LS")})


# ----------------------------------------------------------------------------- driver
def worker(root, outdir, part):
  os.environ.setdefault("JAX_PLATFORMS", "cpu")
  os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
  root = os.path.abspath(root)
  os.chdir(root)
  sys.path.insert(0, root)
  import nanodisco
  assert os.path.dirname(os.path.abspath(nanodisco.__file__)) == os.path.join(root, "nanodisco"), nanodisco.__file__
  t0 = time.time()
  globals()["part_" + part](os.path.abspath(outdir))
  print(f"TIME {part} {time.time() - t0:.1f}s", flush=True)


def run_all(root, outdir, parts, jobs):
  os.makedirs(outdir, exist_ok=True)
  env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_MEM_FRACTION="0.1", PYTHONHASHSEED="0")
  outdir = os.path.abspath(outdir)
  pending = list(parts)
  running = []
  status = {}
  while pending or running:
    while pending and len(running) < jobs:
      p = pending.pop(0)
      log = open(os.path.join(outdir, p + ".log"), "w")
      proc = subprocess.Popen([sys.executable, HERE, root, outdir, "--worker", p], stdout=log,
                              stderr=subprocess.STDOUT, env=env)
      running.append((p, proc, log, time.time()))
    for item in list(running):
      p, proc, log, t0 = item
      if proc.poll() is not None:
        log.close()
        status[p] = (proc.returncode, time.time() - t0)
        running.remove(item)
    time.sleep(0.5)
  summary = {}
  for p in parts:
    rc, dt = status[p]
    js = os.path.join(outdir, p + ".json")
    md5 = json.load(open(js))["md5"] if rc == 0 and os.path.exists(js) else f"FAILED rc={rc}"
    summary[p] = md5
    print(f"{p:9s} {md5}  ({dt:.0f}s)", flush=True)
  old = {}
  sp = os.path.join(outdir, "summary.json")
  if os.path.exists(sp):
    old = json.load(open(sp))
  old.update(summary)
  json.dump(old, open(sp, "w"), indent=1)
  return summary


def compare(a, b, parts=None):
  import numpy as np
  sa = json.load(open(os.path.join(a, "summary.json")))
  sb = json.load(open(os.path.join(b, "summary.json")))
  parts = parts or [p for p in ALL_PARTS if p in sa and p in sb]
  res = {}
  for p in parts:
    if p not in sa or p not in sb:
      res[p] = {"status": "missing"}
      continue
    if sa[p] == sb[p]:
      res[p] = {"status": "bitwise"}
      continue
    fa, fb = os.path.join(a, p + ".npz"), os.path.join(b, p + ".npz")
    if not (os.path.exists(fa) and os.path.exists(fb)):
      res[p] = {"status": "failed", "a": sa[p], "b": sb[p]}
      continue
    ma = dict(l.split("  ", 1)[::-1] for l in open(os.path.join(a, p + ".md5full")).read().split("\n") if l)
    mb = dict(l.split("  ", 1)[::-1] for l in open(os.path.join(b, p + ".md5full")).read().split("\n") if l)
    n_md5_differ = sum(1 for k in ma if mb.get(k) != ma[k])
    za, zb = np.load(fa), np.load(fb)
    diff, worst, nbad = 0.0, None, 0
    keys_a, keys_b = set(za.files), set(zb.files)
    for k in sorted(keys_a & keys_b):
      x, y = za[k], zb[k]
      if x.shape != y.shape:
        nbad += 1
        worst = worst or k + " (shape)"
        continue
      if x.tobytes() == y.tobytes():
        continue
      nbad += 1
      xf, yf = x.astype(np.float64), y.astype(np.float64)
      fin = np.isfinite(xf) & np.isfinite(yf)
      nanmis = int(np.sum(np.isfinite(xf) != np.isfinite(yf)))
      d = float(np.max(np.abs(xf[fin] - yf[fin]))) if fin.any() else 0.0
      if nanmis:
        d = float("inf")
      if d >= diff:
        diff, worst = d, k
    res[p] = {"status": "differs", "max_abs": diff, "n_md5_differ": n_md5_differ, "worst": worst, "n_arrays_differ": nbad,
              "only_a": sorted(keys_a - keys_b)[:5], "only_b": sorted(keys_b - keys_a)[:5]}
  return res


if __name__ == "__main__":
  args = sys.argv[1:]
  if args and args[0] == "--compare":
    r = compare(args[1], args[2], args[3].split(",") if len(args) > 3 else None)
    for p, v in r.items():
      print(f"{p:9s} {json.dumps(v)}")
    sys.exit(0)
  if "--worker" in args:
    i = args.index("--worker")
    worker(args[0], args[1], args[i + 1])
    sys.exit(0)
  root, outdir = args[0], args[1]
  parts = ALL_PARTS
  jobs = 2
  if "--parts" in args:
    parts = tuple(args[args.index("--parts") + 1].split(","))
  if "--jobs" in args:
    jobs = int(args[args.index("--jobs") + 1])
  s = run_all(root, outdir, parts, jobs)
  sys.exit(0 if all(not v.startswith("FAILED") for v in s.values()) else 1)
