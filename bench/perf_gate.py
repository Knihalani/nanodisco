"""CPU-runnable throughput + quality gate for the discrete and continuous inner loops.

Usage:
  python bench/perf_gate.py --write-baseline   # record reports/throughput_baseline.json
  python bench/perf_gate.py                    # compare against the baseline
  python bench/perf_gate.py --quick            # fewer timing repeats
  python bench/perf_gate.py --quality-only     # fingerprint check only, no timing

Needs no GPU and no Brax: discrete uses the procedural "det" MDP, continuous uses
procedural cbandit/cmemory tasks with shipped artifacts.

Quality check: inner-learning validation curves and mean inner losses are
compared with the baseline (rel tol 5e-3, abs 1e-3).  Reordered float math
changes low bits, so exact equality is not required, but a curve that moves
beyond tolerance fails.  Throughput: transitions/s per workload; the speedup is
reported vs the baseline's best-of-N time.  Baseline numbers are only
comparable when taken on the same machine; the verdict also prints a
`ref_probe` (fixed matmul GFLOP/s) so cross-machine drift is visible.

Last line is machine readable:  PERF_GATE verdict=PASS|FAIL quality=... speedup_discrete=... speedup_cont=...
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import jax
import jax.numpy as jnp

from nanodisco import mdps, agent as dagent, rule_episodic, meta_train
from nanodisco import contmdps, agent_cont, rule_cont, cont_train
from nanodisco.core import Adam
from nanodisco.discovery.evaluate import make_env as make_discrete_env

BASELINE = os.path.join(ROOT, "reports", "throughput_baseline.json")
RTOL, ATOL = 5e-3, 1e-3


def _best_time(fn, repeats):
  out = fn()
  jax.block_until_ready(out)  # compile + warm
  if repeats == 0:
    return float("nan"), out
  ts = []
  for _ in range(repeats):
    t0 = time.perf_counter()
    out = fn()
    jax.block_until_ready(out)
    ts.append(time.perf_counter() - t0)
  return min(ts), out


def ref_probe():
  a = jnp.ones((512, 512), jnp.float32)
  f = jax.jit(lambda x: x @ x @ x)
  f(a).block_until_ready()
  t0 = time.perf_counter()
  for _ in range(10):
    f(a).block_until_ready()
  dt = (time.perf_counter() - t0) / 10
  return 2 * 2 * 512 ** 3 / dt / 1e9


def build_discrete(batch=64, inner_steps=4):
  """Returns (jitted fn, args tuple, transitions per call)."""
  d = pickle.load(open(os.path.join(ROOT, "artifacts/nanodisco_rule_v1.pkl"), "rb"))
  rp, agent = d["rule"], d["agents"]["default"]
  mc = dict(d.get("memconfig", {"value_dim": 64, "slots": 512}))
  env = make_discrete_env("det", 50001, batch=batch)
  num_actions, horizon = env["num_actions"], env["horizon"]
  hidden = int(agent["gru_h"]["w"].shape[0])
  # older trees (perf_ab --base) have no mdps.Stepper; the plain step is the same function
  env_step = mdps.Stepper(env) if hasattr(mdps, "Stepper") else (lambda r, s, a: mdps.step(r, s, a, env))
  es, obs, _, _ = mdps.reset(jax.random.PRNGKey(43000), env)
  h = dagent.initial_state(batch, hidden)
  mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                     value_dim=mc.get("value_dim", 64), slots=mc.get("slots", 512))
  rngs = jax.random.split(jax.random.PRNGKey(42000), (inner_steps, horizon))
  vf = lambda p: jnp.zeros((1,))
  scan = jax.jit(lambda carry, rr: meta_train.scan_online_inner_updates_adam_curve_vec(
      carry[0], carry[1], rp, carry[2], env_step, carry[3], carry[4], carry[5], rr,
      num_actions, hidden, 1e-2, vf, val_dim=1, y_cost=0.0, z_cost=0.0,
      inner_backprop=False, rule_impl=rule_episodic, validation_stride=inner_steps + 1))
  carry = (agent, Adam.init(agent), mem, es, obs, h)
  return scan, (carry, rngs), inner_steps * horizon * batch


def discrete(repeats, batch=64):
  scan, (carry, rngs), ntrans = build_discrete(batch=batch)
  t0 = time.perf_counter()
  best, out = _best_time(lambda: scan(carry, rngs), repeats)
  total = time.perf_counter() - t0
  final, val = out
  # fingerprint: validation vector + final param/memory norms
  fp = {"val": np.nan_to_num(np.asarray(val)).ravel().tolist(),
        "leaf_norms": [float(jnp.linalg.norm(x.astype(jnp.float32))) for x in jax.tree.leaves(final[0])],
        "param_norm": float(jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree.leaves(final[0])))),
        "mem_norm": float(jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32) ** 2) for x in jax.tree.leaves(final[5]))))}
  return {"tps": ntrans / best, "best_s": best, "wall_incl_compile_s": total}, fp


def load_cont_rule():
  art = pickle.load(open(os.path.join(ROOT, "artifacts/contbptt_final.pkl"), "rb"))
  rp = dict(art.get("rule", art.get("best", art)))
  rp.setdefault("kernel_tau", jnp.asarray(-1.2, jnp.float32))
  for k in ("_contrast_dir", "_dirscale"):
    if k in rp:
      rp[k] = jnp.asarray(rp[k], jnp.float32)
  return rp


def build_continuous(kind, batch=32, inner_steps=6, epochs=2, rp=None):
  """Returns (jitted fn, args tuple, transitions per call)."""
  rp = load_cont_rule() if rp is None else rp
  H, LAT, KD, VD, SL, MV, NP, HOR = 96, 8, 32, 64, 128, 12, 16, 20
  env = contmdps.make_env(kind, batch, horizon=HOR, act_dim=4, seed=0)
  act_d, obs_dim = env["act_dim"], env["obs_dim"]
  k1, kr = jax.random.split(jax.random.PRNGKey(0))
  ap = agent_cont.init_params(k1, obs_dim, act_d, num_probes=NP, hidden=H, latent=LAT, rank=8, key_dim=KD)
  mem = rule_cont.initial_memory(MV, batch, key_dim=64, value_dim=VD, slots=SL)
  opt = Adam.init(ap)
  es, obs = env["reset"](kr)
  ast = agent_cont.initial_state(batch, H)

  def validation_fn(p):
    def vstep(c, r):
      s, o, hh = c
      out_t, nh = agent_cont.forward(p, hh, o, act_d)
      ns, no, rew, _ = env["step"](jax.random.split(r)[1], s, out_t["mu"])
      return (ns, no, nh), rew
    _, rews = jax.lax.scan(vstep, (es, obs, ast), jax.random.split(jax.random.PRNGKey(123), HOR))
    return jnp.mean(rews)

  rngs = jax.vmap(lambda r: jax.random.split(r, HOR))(jax.random.split(jax.random.PRNGKey(7), inner_steps))
  scan = jax.jit(lambda a, o_, m: cont_train.scan_online_inner_updates_cont(
      a, o_, rp, m, env["step"], es, obs, ast, rngs, act_d, H, 1e-3, validation_fn,
      epochs=epochs, validation_stride=1, y_cost=0.0, z_cost=0.0))
  return scan, (ap, opt, mem), inner_steps * HOR * batch


def continuous(repeats, batch=32):
  rp = load_cont_rule()
  res, fps, t_total = {}, {}, 0.0
  tps_all = []
  for kind in ("cbandit", "cmemory"):
    scan, (ap, opt, mem), ntrans = build_continuous(kind, batch=batch, rp=rp)
    t0 = time.perf_counter()
    best, out = _best_time(lambda: scan(ap, opt, mem), repeats)
    t_total += time.perf_counter() - t0
    _, (vals, losses) = out
    tps_all.append(ntrans / best)
    fps[kind] = {"val_curve": np.asarray(vals).tolist(), "losses": np.asarray(losses).tolist()}
    res[kind] = {"tps": tps_all[-1], "best_s": best}
  res["tps"] = float(np.exp(np.mean(np.log(tps_all))))  # geometric mean
  res["wall_incl_compile_s"] = t_total
  return res, fps


def _close(a, b):
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  if a.shape != b.shape or not np.all(np.isfinite(a) == np.isfinite(b)):
    return False
  m = np.isfinite(a)
  return bool(np.all(np.abs(a[m] - b[m]) <= ATOL + RTOL * np.abs(b[m])))


def compare_fp(cur, base, path=""):
  bad = []
  if isinstance(base, dict):
    for k in base:
      bad += compare_fp(cur.get(k), base[k], f"{path}/{k}") if k in cur else [f"{path}/{k} missing"]
  elif not _close(cur, base):
    bad.append(path)
  return bad


def _enable_compile_cache():
  """Persistent compile cache unless ND_COMPILE_CACHE=0 or one is already set.

  Inline (not nanodisco.compilecache) because perf_ab copies this harness into the
  baseline tree.  tps is measured after warm-up, so only the informational
  compile-inclusive wall changes; executables are identical (bitwise-neutral) and
  XLA_FLAGS are part of the cache key, so flag A/Bs stay separate."""
  if os.environ.get("ND_COMPILE_CACHE", "1") == "0" or jax.config.jax_compilation_cache_dir:
    return
  d = os.environ.get("ND_COMPILE_CACHE_DIR") or os.path.expanduser("~/.jax_compile_cache")
  os.makedirs(d, exist_ok=True)
  jax.config.update("jax_compilation_cache_dir", d)
  jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
  jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--write-baseline", action="store_true")
  ap.add_argument("--quick", action="store_true")
  ap.add_argument("--quality-only", action="store_true",
                  help="check the quality fingerprint only (no timing; safe under machine contention)")
  ap.add_argument("--batch-discrete", type=int, default=64)
  ap.add_argument("--batch-cont", type=int, default=32)
  ap.add_argument("--only", choices=("discrete", "continuous"), default=None)
  ap.add_argument("--json-out", default=None, help="write measurements + fingerprint here (used by perf_ab.py)")
  args = ap.parse_args()
  _enable_compile_cache()
  repeats = 0 if args.quality_only else (3 if args.quick else 7)
  probe = ref_probe()
  nan_c = {"tps": float("nan"), "cbandit": {"tps": float("nan")}, "cmemory": {"tps": float("nan")}}
  d_perf, d_fp = discrete(repeats, args.batch_discrete) if args.only != "continuous" else ({"tps": float("nan")}, {})
  c_perf, c_fp = continuous(repeats, args.batch_cont) if args.only != "discrete" else (nan_c, {})
  cur = {"ref_probe_gflops": probe, "jax": jax.__version__, "backend": jax.default_backend(),
         "batch_discrete": args.batch_discrete, "batch_cont": args.batch_cont,
         "discrete": d_perf, "continuous": c_perf,
         "fingerprint": {"discrete": d_fp, "continuous": c_fp}}
  print(f"ref_probe {probe:.1f} GFLOP/s | discrete {d_perf['tps']:.0f} tps | "
        f"continuous {c_perf['tps']:.0f} tps (cbandit {c_perf['cbandit']['tps']:.0f}, cmemory {c_perf['cmemory']['tps']:.0f})")
  if args.json_out:
    json.dump(cur, open(args.json_out, "w"))
    return 0
  if args.write_baseline:
    os.makedirs(os.path.dirname(BASELINE), exist_ok=True)
    json.dump(cur, open(BASELINE, "w"), indent=1)
    print(f"wrote {BASELINE}")
    print("PERF_GATE verdict=BASELINE_WRITTEN")
    return 0
  if not os.path.exists(BASELINE):
    print("no baseline; run with --write-baseline on unmodified code")
    print("PERF_GATE verdict=NO_BASELINE")
    return 2
  base = json.load(open(BASELINE))
  ran = [w for w in ("discrete", "continuous") if cur["fingerprint"][w]]
  bad = compare_fp({w: cur["fingerprint"][w] for w in ran}, {w: base["fingerprint"][w] for w in ran})
  sd = d_perf["tps"] / base["discrete"]["tps"]
  sc = c_perf["tps"] / base["continuous"]["tps"]
  drift = probe / base["ref_probe_gflops"]
  for b in bad:
    print("QUALITY MISMATCH:", b)
  verdict = "PASS" if not bad else "FAIL"
  print(f"PERF_GATE verdict={verdict} quality={'ok' if not bad else 'MISMATCH'} "
        f"speedup_discrete={sd:.2f}x speedup_cont={sc:.2f}x machine_drift={drift:.2f}")
  return 0 if not bad else 1


if __name__ == "__main__":
  sys.exit(main())
