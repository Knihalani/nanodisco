"""Continuous evaluation harness: NanoDisco-cont rule artifact on Brax envs.

Measures reward/step learning curve (deterministic policy), wall-clock, trans/s.
Usage: python bench/cont_evaluate.py RULE_PKL ENV [n_updates] [batch]
Opt-in env flags: NANODISCO_COMPILE_ONCE=1 (CB5: rule/env state/rngs as jit
arguments), NANODISCO_BRAX_LS=<mode> (generalized solver, nanodisco.brax_fast).
"""

from __future__ import annotations

import os
import sys
import time
import pickle

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import contenvs, agent_cont, rule_cont, cont_train
from nanodisco.core import Adam
from nanodisco.compilecache import enable as enable_compile_cache

HIDDEN = 96
LATENT = 8
KEY_DIM = 32
VALUE_DIM = 64
SLOTS = 128
MEMVEC = 12
NUM_PROBES = 16
HORIZON = 20
_COMPILED = {}  # AOT executables for compile_once runners, keyed by arg shapes
_RUNNERS = {}  # compile-once cache: (env, batch, n_updates, lr, epochs) -> (env, jitted runner)


def evaluate(rule, env_name, n_updates=200, batch=256, inner_lr=1e-3, epochs=2, seed=0,
             compile_once=None):
  if compile_once is None:
    compile_once = os.environ.get("NANODISCO_COMPILE_ONCE", "0") == "1"
  ckey = (env_name, batch, n_updates, inner_lr, epochs)
  if compile_once and ckey in _RUNNERS:
    env, jrun = _RUNNERS[ckey]
  else:
    env, jrun = contenvs.make_env(env_name, batch, horizon=HORIZON), None
  act_dim, obs_dim = env["act_dim"], env["obs_dim"]
  rng = jax.random.PRNGKey(seed)
  rng, k1, kr = jax.random.split(rng, 3)
  aparams = agent_cont.init_params(k1, obs_dim, act_dim, num_probes=NUM_PROBES,
                                   hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
  memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
  opt = Adam.init(aparams)
  env_state, obs = env["reset"](kr)
  astate = agent_cont.initial_state(batch, HIDDEN)

  def validation_fn(p):
    def vstep(carry, step_rng):
      es, o, hh = carry
      out_t, new_h = agent_cont.forward(p, hh, o, act_dim)
      act_rng, env_rng = jax.random.split(step_rng)
      nes, nobs, rew, term = env["step"](env_rng, es, out_t["mu"])
      return (nes, nobs, new_h), rew
    vr = jax.random.split(jax.random.PRNGKey(123), HORIZON)
    _, rews = jax.lax.scan(vstep, (env_state, obs, astate), vr)
    return jnp.mean(rews)

  rngs = jax.random.split(jax.random.PRNGKey(7), n_updates)
  rngs = jax.vmap(lambda r: jax.random.split(r, HORIZON))(rngs)
  if compile_once:
    # CB5: rule params, env state, obs, agent state and rngs are jit arguments
    # (not baked-in constants): smaller HLO, and one executable can be reused
    # across rules / seeds of the same shapes.  Same values, same program.
    def run(ap, op, rm, rl, es0, o0, h0, rg):
      def vfn(p):
        def vstep(carry, step_rng):
          es, o, hh = carry
          out_t, new_h = agent_cont.forward(p, hh, o, act_dim)
          act_rng, env_rng = jax.random.split(step_rng)
          nes, nobs, rew, term = env["step"](env_rng, es, out_t["mu"])
          return (nes, nobs, new_h), rew
        vr = jax.random.split(jax.random.PRNGKey(123), HORIZON)
        _, rews = jax.lax.scan(vstep, (es0, o0, h0), vr)
        return jnp.mean(rews)
      return cont_train.scan_online_inner_updates_cont(
          ap, op, rl, rm, env["step"], es0, o0, h0, rg,
          act_dim, HIDDEN, inner_lr, vfn, epochs=epochs, validation_stride=4)
    if jrun is None:
      jrun = jax.jit(run)
      _RUNNERS[ckey] = (env, jrun)
    args = (aparams, opt, memory, rule, env_state, obs, astate, rngs)
  else:
    jrun = jax.jit(lambda ap, op, rm: cont_train.scan_online_inner_updates_cont(
        ap, op, rule, rm, env["step"], env_state, obs, astate, rngs,
        act_dim, HIDDEN, inner_lr, validation_fn, epochs=epochs, validation_stride=4))
    args = (aparams, opt, memory)

  if os.environ.get("ND_CONTEVAL_WARM", "0") == "1":
    # legacy timing: first call = compile + one execution, then a second, timed execution
    t0 = time.time()
    carry, (vals, losses) = jrun(*args)
    jax.block_until_ready(vals)
    compile_t = time.time() - t0
    t0 = time.time()
    carry, (vals, losses) = jrun(*args)
    jax.block_until_ready(vals)
    dt = time.time() - t0
  else:
    # AOT: compile separately, execute ONCE (the old second call re-ran the whole
    # identical scan only for timing).  Same executable, same inputs => same values.
    # compile_time is now pure compile; wall_time is the first execution.
    t0 = time.time()
    ak = None
    if compile_once:  # keep the in-process reuse that _RUNNERS gave the jitted runner
      ak = (ckey, jax.tree.structure(args),
            tuple((np.shape(x), np.result_type(x)) for x in jax.tree.leaves(args)))
    compiled = _COMPILED.get(ak) if ak is not None else None
    if compiled is None:
      compiled = jrun.lower(*args).compile()
      if ak is not None:
        _COMPILED[ak] = compiled
    compile_t = time.time() - t0
    t0 = time.time()
    carry, (vals, losses) = compiled(*args)
    jax.block_until_ready(vals)
    dt = time.time() - t0
  total = n_updates * HORIZON * batch
  v = np.asarray(vals)
  return {"curve": v, "trans_per_s": total / dt, "wall_time": dt, "losses": np.asarray(losses),
          "compile_time": compile_t, "total_transitions": total}


def load_rule(path):
  art = pickle.load(open(path, "rb"))
  if "best" in art:
    r = art["best"]
  else:
    r = dict(art.get("rule", art))
  if "kernel_tau" not in r:
    r["kernel_tau"] = jnp.asarray(0.0, dtype=jnp.float32)
  return r


def main():
  enable_compile_cache()
  rule_path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/contwave2_final.pkl"
  env_name = sys.argv[2] if len(sys.argv) > 2 else "halfcheetah"
  n_updates = int(sys.argv[3]) if len(sys.argv) > 3 else 200
  batch = int(sys.argv[4]) if len(sys.argv) > 4 else 256
  rule = load_rule(rule_path)
  res = evaluate(rule, env_name, n_updates, batch)
  v = res["curve"]
  vv = v[~np.isnan(v)]
  print(f"{env_name} | {rule_path}")
  print(f"trans/s {res['trans_per_s']:,.0f} | wall {res['wall_time']:.1f}s for {res['total_transitions']} transitions | compile+first {res['compile_time']:.1f}s")
  print("reward/step curve:", np.array2string(vv, precision=3, max_line_width=140))
  print(f"first={vv[0]:.3f} last={vv[-1]:.3f} max={np.max(vv):.3f}")
  pickle.dump(res, open(f"/tmp/cont_eval_{env_name}.pkl", "wb"))


if __name__ == "__main__":
  main()
