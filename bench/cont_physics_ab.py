"""A/B of generalized-backend solver modes (nanodisco.brax_fast): trajectory equivalence + physics tps.

Usage: python bench/cont_physics_ab.py ENV BATCH STEPS original,while,parallel,chunked:16,parallel_exact
First mode is the reference; later modes report bitwise/max-abs obs diffs vs it.
"""
import os, sys, time, json
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jax, jax.numpy as jnp, numpy as np
from nanodisco import brax_fast, contenvs

env_name = sys.argv[1]; B = int(sys.argv[2]); T = int(sys.argv[3])
modes = sys.argv[4].split(",")
reps = int(os.environ.get("REPS", "3"))
out = {}
ref = None
for mode in modes:
  brax_fast.install(mode)
  env = contenvs.make_env(env_name, B, linesearch=mode)
  acts = jax.random.uniform(jax.random.PRNGKey(1), (T, B, env["act_dim"]), minval=-1, maxval=1)
  carry0, obs0 = jax.jit(env["reset"])(jax.random.PRNGKey(0))
  @jax.jit
  def roll(carry, acts):
    def f(c, a):
      c, o, r, d = env["step"](None, c, a)
      return c, (o, r, d)
    return jax.lax.scan(f, carry, acts)
  t0 = time.time(); c, (o, r, d) = roll(carry0, acts); jax.block_until_ready(o); tc = time.time() - t0
  ts = []
  for _ in range(reps):
    t0 = time.time(); c, (o, r, d) = roll(carry0, acts); jax.block_until_ready(o); ts.append(time.time() - t0)
  tps = B * T / min(ts)
  o = np.asarray(o); r = np.asarray(r); d = np.asarray(d)
  rec = dict(compile_s=round(tc, 1), tps=round(tps, 1), run_s=round(min(ts), 3), ret_mean=float(r.sum(0).mean()), done=float(d.sum()))
  if ref is None:
    ref = (o, r)
  else:
    diff = np.abs(o - ref[0]).max(axis=(1, 2))
    rec["bitwise_all"] = bool((o == ref[0]).all())
    first = np.nonzero(diff > 0)[0]
    rec["first_diff_step"] = int(first[0]) if len(first) else None
    for h in (1, 10, 50, 100, T):
      if h <= T: rec[f"maxabs@{h}"] = float(diff[:h].max())
    rec["ret_absdiff_mean"] = float(np.abs(r.sum(0) - ref[1].sum(0)).mean())
  out[mode] = rec
  print(env_name, B, T, mode, json.dumps(rec), flush=True)
