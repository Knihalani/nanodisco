"""Bit-exactness check: nanodisco.minatar_fast vs gymnax MinAtar (reference), CPU, ~2-3 min.

  python bench/minatar_fast_check.py            # trajectories + one-step fuzz + end-to-end pixel term
  python bench/minatar_fast_check.py --full     # also cma_refine_groups pixel term and bench run_bench path
  python bench/minatar_fast_check.py --envs Freeway-MinAtar,Breakout-MinAtar

Everything is compared with np.array_equal (bitwise), not tolerances:
  1. trajectories: pixelenvs.make_gymnax_env vs minatar_fast (plain and packed carry) in a jitted scan with
     random actions; reset obs, every step's obs/reward/done and the full gymnax EnvState (incl. auto-reset).
  2. fuzz: one step from random reachable-shaped states (full slots, ramping, time-outs, corner bounces...)
     vs jax.vmap(gymnax env.step).  Trajectories alone missed a Breakout corner-bounce bug once.
  3. end-to-end discovery pixel term: meta_train.scan_online_inner_updates_adam (all outputs: agent params,
     opt state, env carry) and pixelenvs.make_probe_eval, through pixelenvs.make_env with ND_FAST_MINATAR=0/1.
  --full 4. blackbox_groups.cma_refine_groups with only that pixel term (pop fitnesses, center, final rule).
  --full 5. bench/nanodisco_pixel_bench.run_bench curves (deploy / multi-seed bench path).
Last line: MINATAR_FAST_CHECK PASS|FAIL
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

import pickle
import warnings

import numpy as np
import jax
import jax.numpy as jnp
import gymnax

from nanodisco import pixelenvs, minatar_fast, meta_train, rule_episodic, agent as compact_agent
from nanodisco.core import Adam
from gymnax.environments.minatar import freeway as g_fw, asterix as g_ax, space_invaders as g_si, breakout as g_bo

warnings.filterwarnings("ignore")
ENVS = list(minatar_fast.FAST_ENVS)
FAILS = []


def check(tag, ok):
  print(f"  {'ok  ' if ok else 'FAIL'} {tag}", flush=True)
  if not ok:
    FAILS.append(tag)


def same_tree(a, b):
  la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
  if len(la) != len(lb):
    return False
  for x, y in zip(la, lb):
    x, y = np.asarray(x), np.asarray(y)
    if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
      return False
  return True


# ---------------------------------------------------------------------------------------------- 1
def rollout(env, B, T, seed, up_bias=False):
  def f(c, k):
    carry, _ = c
    ka, ks = jax.random.split(k)
    a = jax.random.randint(ka, (B,), 0, env["num_actions"])
    if up_bias:
      a = jnp.where(jax.random.uniform(ka, (B,)) < 0.8, 1, a)
    nc, o, r, d = env["step"](ks, carry, a)
    st = env["unpack"](nc[0]) if "unpack" in env else nc[0]
    return (nc, o), (o, r, d, st, nc[1])
  carry, o0 = env["reset"](jax.random.PRNGKey(seed))
  run = jax.jit(lambda c: jax.lax.scan(f, c, jax.random.split(jax.random.PRNGKey(seed + 100), T)))
  _, ys = run((carry, o0))
  return o0, ys


def trajectories(name):
  cases = [(16, 600, 0, False), (3, 600, 1, False)]
  if name == "Freeway-MinAtar":  # episodes last 2500 steps; up-bias exercises wins + time-out reset
    cases = [(8, 2600, 2, True)]
  for B, T, seed, ub in cases:
    o0, ref = rollout(pixelenvs.make_gymnax_env(name, B), B, T, seed, ub)
    for packed in (False, True):
      o1, new = rollout(minatar_fast.make_fast_env(name, B, packed=packed), B, T, seed, ub)
      ends = int(np.asarray(ref[2]).sum())
      check(f"trajectory B={B} T={T} seed={seed}{' up-biased' if ub else ''}{' packed' if packed else ''} "
            f"({ends} episode ends)", np.array_equal(o0, o1) and same_tree(ref, new))


# ---------------------------------------------------------------------------------------------- 2
def fuzz_states(name, k, N):
  ks = jax.random.split(k, 16)
  ri = lambda kk, lo, hi: jax.random.randint(kk, (N,), lo, hi)
  times = lambda kk, vals: jax.random.choice(kk, jnp.array(vals), (N,)).astype(jnp.int32)
  F = jnp.zeros((N,), bool)
  rows = jnp.broadcast_to(jnp.arange(1, 9), (N, 8))
  if name == "Freeway-MinAtar":
    sp = jax.random.randint(ks[0], (N, 8), 1, 6) * (2 * jax.random.randint(ks[1], (N, 8), 0, 2) - 1)
    c2 = jax.random.randint(ks[3], (N, 8), 0, 6) % (jnp.abs(sp) + 1)
    cars = jnp.stack([jax.random.randint(ks[2], (N, 8), 0, 10), rows, c2, sp], -1).astype(jnp.int32)
    s = g_fw.EnvState(pos=ri(ks[4], 1, 10), cars=cars, move_timer=ri(ks[5], 0, 4),
                      time=times(ks[6], [0, 5, 2497, 2498, 2499]), terminal=F)
    return s, ri(ks[7], 0, 3)
  if name == "Asterix-MinAtar":
    fill = jax.random.uniform(ks[0], (N, 8)) < jax.random.uniform(ks[1], (N, 1))
    E = jnp.stack([jax.random.randint(ks[2], (N, 8), 0, 10), rows,
                   jax.random.randint(ks[3], (N, 8), 0, 2), jax.random.randint(ks[4], (N, 8), 0, 2),
                   jnp.ones((N, 8), jnp.int32)], -1)
    E = (E * fill[..., None]).astype(jnp.int32)
    s = g_ax.EnvState(player_x=ri(ks[5], 0, 10), player_y=ri(ks[6], 1, 9), shot_timer=jnp.zeros((N,), jnp.int32),
                      spawn_speed=ri(ks[7], 1, 11), spawn_timer=ri(ks[8], 0, 3), move_speed=ri(ks[9], 0, 6),
                      move_timer=ri(ks[10], 0, 3), ramp_timer=ri(ks[11], -1, 3), ramp_index=ri(ks[12], 0, 12),
                      entities=E, time=times(ks[13], [0, 50, 998, 999]), terminal=F)
    return s, ri(ks[14], 0, 5)
  if name == "SpaceInvaders-MinAtar":
    dens = jax.random.uniform(ks[0], (N, 1, 1)) ** 3
    m = lambda kk, p: (jax.random.uniform(kk, (N, 10, 10)) < p).astype(jnp.float32)
    s = g_si.EnvState(pos=ri(ks[4], 0, 10), f_bullet_map=m(ks[2], 0.08), e_bullet_map=m(ks[3], 0.08),
                      alien_map=m(ks[1], dens * 0.5), alien_dir=2 * ri(ks[5], 0, 2) - 1,
                      enemy_move_interval=ri(ks[6], 5, 13), alien_move_timer=ri(ks[7], 0, 2),
                      alien_shot_timer=ri(ks[8], 0, 2), ramp_index=ri(ks[9], 0, 5), shot_timer=ri(ks[10], 0, 3),
                      ramping=jax.random.uniform(ks[11], (N,)) < 0.8, time=times(ks[12], [0, 50, 998, 999]),
                      terminal=F)
    return s, ri(ks[13], 0, 4)
  if name == "Breakout-MinAtar":
    dens = jax.random.uniform(ks[0], (N, 1, 1)) ** 2
    bm = ((jax.random.uniform(ks[1], (N, 10, 10)) < dens) & (jnp.arange(10)[None, :, None] < 9)).astype(jnp.float32)
    by, bx = ri(ks[2], 0, 9), ri(ks[3], 0, 10)
    s = g_bo.EnvState(ball_y=by, ball_x=bx, ball_dir=ri(ks[4], 0, 4), pos=ri(ks[7], 0, 10), brick_map=bm,
                      strike=jax.random.uniform(ks[8], (N,)) < 0.3,
                      last_y=jnp.clip(by + 2 * ri(ks[5], 0, 2) - 1, 0, 8),
                      last_x=jnp.clip(bx + 2 * ri(ks[6], 0, 2) - 1, 0, 9),
                      time=times(ks[9], [0, 50, 998, 999]), terminal=F)
    return s, ri(ks[10], 0, 3)
  raise KeyError(name)


def fuzz(name, rounds=3, N=10000):
  genv, gp = gymnax.make(name)
  ref = jax.jit(lambda k, s, a: jax.vmap(lambda kk, ss, aa: genv.step(kk, ss, aa, gp)[:4])(k, s, a))
  new = jax.jit(minatar_fast.STEP_BATCH[name])
  ok = True
  for rd in range(rounds):
    s, a = fuzz_states(name, jax.random.PRNGKey(100 + rd), N)
    keys = jax.random.split(jax.random.PRNGKey(7 + rd), N)
    ok &= same_tree(ref(keys, s, a), new(keys, s, a))
  check(f"one-step fuzz over {rounds * N} random states", ok)


# ---------------------------------------------------------------------------------------------- 3
def pixel_term(name, mode, inner=20, B=16, H=20):
  """The pieces of blackbox_groups.pixel_one: online inner training scan + greedy probe, via pixelenvs.make_env."""
  os.environ["ND_FAST_MINATAR"] = mode
  art = pickle.load(open(os.path.join(ROOT, "artifacts/nanodisco_rule_v2.pkl"), "rb"))
  rule_episodic.apply_artifact_arch(art)
  rp, mc = art["rule"], art["memconfig"]
  env = pixelenvs.make_env(name, B, H)
  ev = pixelenvs.make_env(name, B, H)
  A = env["num_actions"]
  ag = compact_agent.init_params(jax.random.PRNGKey(500), env["obs_dim"], A, hidden=64, latent=8, rank=8,
                                 torso=(48,), key_dim=32, key_mode=3)
  mem = rule_episodic.initial_memory(memory=12, batch_size=B, key_dim=64, value_dim=mc["value_dim"], slots=mc["slots"])
  probe = pixelenvs.make_probe_eval(ev, 64, A, chunk_steps=200, greedy=True)
  carry, obs = env["reset"](jax.random.PRNGKey(1001))
  rngs = jax.random.split(jax.random.PRNGKey(42), (inner, H))

  @jax.jit
  def train(carry, obs, rngs):
    h = compact_agent.initial_state(B, 64)
    return meta_train.scan_online_inner_updates_adam(ag, Adam.init(ag), rp, mem, env["step"], carry, obs, h, rngs,
                                                     A, 64, 1e-2, y_cost=0.0, z_cost=0.0, inner_backprop=False,
                                                     rule_impl=rule_episodic)
  out = train(carry, obs, rngs)  # (agent params, opt state, env carry, obs, gru state, rule memory)
  return out, probe(out[0]), env


def end_to_end(name):
  ref_out, ref_probe, _ = pixel_term(name, "0")
  for mode in ("1", "packed"):
    out, pr, env = pixel_term(name, mode)
    if mode == "packed":  # packed carry pytree differs by design: unpack it back to the gymnax EnvState
      (pc, ph) = out[2]
      out = out[:2] + ((env["unpack"](pc), ph),) + out[3:]
    check(f"end-to-end pixel term ND_FAST_MINATAR={mode}: agent params, opt state, env carry, rule memory, "
          f"greedy probe {float(pr):.6f}", same_tree(ref_out, out) and np.array_equal(np.asarray(ref_probe), np.asarray(pr)))


# ---------------------------------------------------------------------------------------------- full
def blackbox(name):
  from nanodisco.discovery import blackbox_groups as bbg
  art = pickle.load(open(os.path.join(ROOT, "artifacts/nanodisco_rule_v2.pkl"), "rb"))
  rule_episodic.apply_artifact_arch(art)
  calls = []
  real_np = bbg.np

  class _NP:  # record the population fitness vector handed to argsort
    def __getattr__(self, k):
      return getattr(real_np, k)

    def argsort(self, a, *args, **kw):
      calls.append(real_np.array(a, copy=True))
      return real_np.argsort(a, *args, **kw)
  bbg.np = _NP()
  res = {}
  try:
    for mode in ("0", "1"):
      os.environ["ND_FAST_MINATAR"] = mode
      calls.clear()
      snap, info = bbg.cma_refine_groups(rule_episodic, dict(art["rule"]), dict(art["memconfig"]), batch=16, pop=4,
                                         iters=1, pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1],
                                         groups=[], pixel_envs=(name,), pixel_inner_steps=20, log=False, seed=3)
      res[mode] = ([c.copy() for c in calls], info["hist"], info["best"], snap["rule"], snap["best_rule"])
  finally:
    bbg.np = real_np
  a, b = res["0"], res["1"]
  check(f"blackbox_groups.cma_refine_groups pixel term: pop fitnesses {np.round(a[0][0], 4).tolist()}, center, "
        "final rule", same_tree(a, b))


def bench_path(name):
  import nanodisco_pixel_bench as npb
  outs = {}
  for mode in ("0", "1"):
    os.environ["ND_FAST_MINATAR"] = mode
    r = npb.run_bench(name, artifact=os.path.join(ROOT, "artifacts/nanodisco_rule_v2.pkl"), inner_steps=50,
                      eval_stride=25)
    outs[mode] = r["curve_interactions_greedyreturn"]
  check(f"nanodisco_pixel_bench.run_bench curve {outs['1']}", outs["0"] == outs["1"])


def main():
  envs = ENVS
  if "--envs" in sys.argv:
    envs = sys.argv[sys.argv.index("--envs") + 1].split(",")
  full = "--full" in sys.argv
  prev = os.environ.get("ND_FAST_MINATAR")
  print(f"gymnax {pixelenvs._gymnax_version()} (verified {minatar_fast.VERIFIED_GYMNAX}), jax {jax.__version__}, "
        f"auto mode -> {pixelenvs.fast_minatar_mode() if prev is None else '(ND_FAST_MINATAR=' + prev + ')'}")
  t0 = time.time()
  for name in envs:
    print(f"{name}:", flush=True)
    trajectories(name)
    fuzz(name)
    end_to_end(name)
    if full:
      blackbox(name)
      bench_path(name)
  if prev is None:
    os.environ.pop("ND_FAST_MINATAR", None)
  else:
    os.environ["ND_FAST_MINATAR"] = prev
  print(f"({time.time() - t0:.0f}s)")
  print(f"MINATAR_FAST_CHECK {'PASS' if not FAILS else 'FAIL'}" + (f" failures={FAILS}" if FAILS else ""))
  sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
  main()
