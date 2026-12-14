"""Continuous proof-of-life: NanoDisco-cont on Brax HalfCheetah.

Measures reward/step learning curve and wall-clock throughput for the
probe-action continuous system.  Usage:
  python bench/cont_proof.py [env_name] [n_updates] [batch]
"""

from __future__ import annotations

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import contenvs, agent_cont, rule_cont, cont_train
from nanodisco.core import Adam
from nanodisco.compilecache import enable as enable_compile_cache


def main():
  enable_compile_cache()
  env_name = sys.argv[1] if len(sys.argv) > 1 else "halfcheetah"
  n_updates = int(sys.argv[2]) if len(sys.argv) > 2 else 200
  batch = int(sys.argv[3]) if len(sys.argv) > 3 else 256
  horizon = 20
  hidden = 96
  latent = 16
  rank = 16
  key_dim = 16
  value_dim = 32
  slots = 128
  num_probes = 32

  env = contenvs.make_env(env_name, batch, horizon=horizon)
  rng = jax.random.PRNGKey(0)
  rng, k1, k2 = jax.random.split(rng, 3)
  aparams = agent_cont.init_params(k1, env["obs_dim"], env["act_dim"],
                                   num_probes=num_probes, hidden=hidden, latent=latent,
                                   rank=8, key_dim=key_dim)
  feature_dim = 8 + 2 * latent
  rparams = rule_cont.init_params(k2, feature_dim, latent=latent, hidden=64, memory=24,
                                  rank=rank, key_dim=key_dim, value_dim=value_dim, slots=slots,
                                  key_input_dim=key_dim, state_key_dim=key_dim)
  rparams = dict(rparams)
  rparams["kernel_tau"] = jnp.asarray(0.0, dtype=jnp.float32)
  memory = rule_cont.initial_memory(24, batch, key_dim=key_dim, value_dim=value_dim, slots=slots)
  opt = Adam.init(aparams)

  rng, kr = jax.random.split(rng)
  env_state, obs = env["reset"](kr)
  astate = agent_cont.initial_state(batch, hidden)

  # validation: mean reward over a fresh rollout with current policy (no learning)
  def validation_fn(p):
    def vstep(carry, step_rng):
      es, o, hh = carry
      out_t, new_h = agent_cont.forward(p, hh, o, env["act_dim"])
      act_rng, env_rng = jax.random.split(step_rng)
      action = agent_cont.sample_action(p, out_t, act_rng)
      nes, nobs, rew, term = env["step"](env_rng, es, action)
      new_h = jnp.where(term[:, None], jnp.zeros_like(new_h), new_h)
      return (nes, nobs, new_h), rew
    vr = jax.random.split(jax.random.PRNGKey(123), horizon)
    _, rews = jax.lax.scan(vstep, (env_state, obs, astate), vr)
    return jnp.mean(rews)

  rngs = jax.random.split(jax.random.PRNGKey(7), (n_updates, horizon))
  # scan expects (n_updates, horizon, ...) rng tree; split per step then per rollout step
  rngs = jax.random.split(jax.random.PRNGKey(7), n_updates)
  rngs = jax.vmap(lambda r: jax.random.split(r, horizon))(rngs)

  scan = jax.jit(lambda ap, op, rm: cont_train.scan_online_inner_updates_cont(
      ap, op, rparams, rm, env["step"], env_state, obs, astate, rngs,
      env["act_dim"], hidden, 3e-3, validation_fn, epochs=2,
      validation_stride=10))

  print(f"env={env_name} act_dim={env['act_dim']} obs_dim={env['obs_dim']} batch={batch} probes={num_probes}")
  t0 = time.time()
  carry, (vals, losses) = scan(aparams, opt, memory)
  jax.block_until_ready(vals)
  compile_t = time.time() - t0
  print(f"compile+run: {compile_t:.1f}s")

  t0 = time.time()
  carry, (vals, losses) = scan(aparams, opt, memory)
  jax.block_until_ready(vals)
  dt = time.time() - t0
  total_trans = n_updates * horizon * batch
  print(f"warm run: {dt:.1f}s, {total_trans/dt:,.0f} trans/s, {total_trans} transitions")

  v = np.asarray(vals)
  print("validation reward/step curve (every 10 updates):")
  print(np.array2string(v[~np.isnan(v)], precision=3, max_line_width=120))
  print(f"first={v[~np.isnan(v)][0]:.3f} last={v[~np.isnan(v)][-1]:.3f} max={np.nanmax(v):.3f}")


if __name__ == "__main__":
  main()
