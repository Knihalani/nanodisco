"""Continuous validation battery: multi-seed regret curves on procedural tasks
and Brax transfer for a continuous rule artifact.

Usage: python bench/cont_validate.py RULE_PKL [mode]  mode=procedural|brax|all
"""
from __future__ import annotations

import sys
import pickle

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import contmdps, contenvs, agent_cont, rule_cont, cont_train
from nanodisco.core import Adam
from nanodisco.compilecache import enable as enable_compile_cache

HIDDEN, LATENT, KEY_DIM, VALUE_DIM, SLOTS, MEMVEC, NUM_PROBES, HORIZON = 96, 8, 32, 64, 128, 12, 16, 20


def load_rule(path):
  art = pickle.load(open(path, "rb"))
  r = art.get("rule", art.get("best"))
  if r is None:
    r = art
  r = dict(r)
  if "kernel_tau" not in r:
    r["kernel_tau"] = jnp.asarray(-1.2, dtype=jnp.float32)
  for fk in ("_contrast_dir", "_dirscale"):
    if fk in r:
      r[fk] = jnp.asarray(r[fk], dtype=jnp.float32)
  return r


def curve_on_env(rparams, env, batch, inner_steps, inner_lr=1e-3, seed=0, epochs=2):
  act_d, obs_dim = env["act_dim"], env["obs_dim"]
  rng = jax.random.PRNGKey(seed)
  rng, k1, kr = jax.random.split(rng, 3)
  aparams = agent_cont.init_params(k1, obs_dim, act_d, num_probes=NUM_PROBES,
                                   hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
  memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
  opt = Adam.init(aparams)
  env_state, obs = env["reset"](kr)
  astate = agent_cont.initial_state(batch, HIDDEN)

  def validation_fn(p):
    def vstep(carry, step_rng):
      es, o, hh = carry
      out_t, new_h = agent_cont.forward(p, hh, o, act_d)
      act_rng, env_rng = jax.random.split(step_rng)
      nes, nobs, rew, term = env["step"](env_rng, es, out_t["mu"])
      return (nes, nobs, new_h), rew
    vr = jax.random.split(jax.random.PRNGKey(123), HORIZON)
    _, rews = jax.lax.scan(vstep, (env_state, obs, astate), vr)
    return jnp.mean(rews)

  rngs = jax.random.split(jax.random.PRNGKey(7 + seed), inner_steps)
  rngs = jax.vmap(lambda r: jax.random.split(r, HORIZON))(rngs)
  scan = jax.jit(lambda ap, op, rm: cont_train.scan_online_inner_updates_cont(
      ap, op, rparams, rm, env["step"], env_state, obs, astate, rngs,
      act_d, HIDDEN, inner_lr, validation_fn, epochs=epochs, validation_stride=max(1, inner_steps // 8), y_cost=0.0, z_cost=0.0))
  carry, (vals, losses) = scan(aparams, opt, memory)
  v = np.asarray(vals)
  return v[~np.isnan(v)]


def main():
  enable_compile_cache()
  path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/contbptt_final.pkl"
  mode = sys.argv[2] if len(sys.argv) > 2 else "all"
  rparams = load_rule(path)
  batch, inner_steps = 64, 64

  print(f"validating {path}")
  if mode in ("procedural", "all"):
    for kind in ("cbanditd", "cbandit", "ctrack", "cmemory"):
      curves = []
      for seed in (0, 1):
        env = contmdps.make_env(kind, batch, horizon=HORIZON, act_dim=4, seed=seed)
        v = curve_on_env(rparams, env, batch, inner_steps, seed=seed)
        opt_r = float(np.mean(env["opt_reward"]))
        curves.append(opt_r - v)
      m = np.mean(curves, axis=0)
      print(f"{kind}: regret curve {np.array2string(m, precision=3, max_line_width=140)}")
      print(f"  start {m[0]:.3f} end {m[-1]:.3f} min {np.min(m):.3f}")
  if mode in ("brax", "all"):
    for envname in ("halfcheetah", "hopper"):
      env = contenvs.make_env(envname, batch, horizon=HORIZON)
      v = curve_on_env(rparams, env, batch, inner_steps, seed=0)
      print(f"{envname}: reward/step curve {np.array2string(v, precision=3, max_line_width=140)}")
      print(f"  start {v[0]:.3f} end {v[-1]:.3f} max {np.max(v):.3f}")


if __name__ == "__main__":
  main()
