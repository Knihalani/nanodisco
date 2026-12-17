"""MJX dexterous-manipulation env adapter (mujoco_playground LeapHand cube).

Same batched auto-resetting dict interface as contenvs.make_env so the
continuous deployment machinery runs unchanged.  Auto-reset is manual (mjx
playground envs are single-agent; batch via vmap, reset substitution via
done-masked tree select).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def make_env(name: str = "LeapCubeRotateZAxis", batch: int = 256, horizon: int = 20):  # works for locomotion envs too
  import nanodisco.mjx_solver_patch  # reverse-mode solver patch
  import os as _os
  try:
    from mujoco_playground import manipulation
    env = manipulation.load(name, config_overrides={"impl": _os.environ.get("MJX_IMPL", "jax"), "naconmax": int(_os.environ.get("MJX_NACONMAX", "2048")), "njmax": int(_os.environ.get("MJX_NJMAX", "48"))})
  except Exception:
    from mujoco_playground import locomotion
    env = locomotion.load(name, config_overrides={"impl": _os.environ.get("MJX_IMPL", "jax")})
  act_dim = env.action_size
  def flatify(obs):
    if isinstance(obs, dict):
      key = "privileged_state" if _os.environ.get("MJX_PRIVILEGED", "1") == "1" and "privileged_state" in obs else "state"
      obs = obs[key]
    return obs

  obs0 = jax.jit(env.reset)(jax.random.PRNGKey(0)).obs
  flat_dim = int(flatify(obs0).shape[-1])

  def augment(obs, phase):
    flat = flatify(obs).reshape((batch, -1)).astype(jnp.float32)
    return jnp.concatenate([flat, phase[:, None]], axis=-1)

  def reset(rng):
    rngs = jax.random.split(rng, batch)
    state = jax.vmap(env.reset)(rngs)
    phase = jnp.zeros((batch,), dtype=jnp.float32)
    return (state, phase), augment(state.obs, phase)

  def _where_done(done, fresh, old):
    def fn(f, o):
      if not isinstance(f, jnp.ndarray):
        return o
      shape = (done.shape[0],) + (1,) * (o.ndim - 1)
      return jnp.where(done.reshape(shape), f, o)
    return jax.tree.map(fn, fresh, old)

  def step(rng, carry, action):
    state, phase = carry
    rngs = jax.random.split(rng, batch)
    ns = jax.vmap(env.step)(state, action)
    done = ns.done.astype(jnp.float32) > 0.5
    reward = ns.reward.astype(jnp.float32) * float(_os.environ.get("MJX_REWSCALE", "1"))
    obs_out = augment(ns.obs, jnp.mod(phase + 1.0 / horizon, 1.0))
    fresh = jax.vmap(env.reset)(rngs)
    ns2 = _where_done(done, fresh, ns)
    new_phase = jnp.mod(phase + 1.0 / horizon, 1.0)
    new_phase = jnp.where(done, jnp.zeros_like(phase), new_phase)
    return (ns2, new_phase), obs_out, reward, done.astype(jnp.float32)

  return {
      "name": name,
      "batch_size": batch,
      "act_dim": act_dim,
      "obs_dim": flat_dim + 1,
      "horizon": horizon,
      "reset": reset,
      "step": step,
      "continuous": True,
      "_raw_env": env,
  }
