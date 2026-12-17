"""Brax continuous-control environment adapters (pure continuous actions).

step() takes continuous action vectors (batch, act_dim) in [-1,1]^d directly.
Same batched auto-resetting interface as pixelenvs: rollout-phase clock channel
appended to observations so the rule memory keying distribution matches training.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp


def make_env(name: str, batch: int, horizon: int = 20, backend: str = None,
             linesearch: str | None = None):
  """backend: Brax physics backend ('generalized' default = previous behaviour;
  'spring' / 'positional' / 'mjx' selectable).  linesearch: generalized-backend
  constraint solver loop strategy, see nanodisco.brax_fast (None -> env var
  NANODISCO_BRAX_LS, default 'original' = unpatched jaxopt)."""
  if backend is None:
    backend = os.environ.get("BRAX_BACKEND", "generalized")
  if name.lower().startswith(("leapcube", "mjxhand", "panda", "go1", "mjx")):
    from . import mjxhand
    nl = name.lower()
    if "panda" in nl:
      envname = "PandaPickCubeOrientation" if "orient" in nl else "PandaPickCubeCartesian"
    elif nl.startswith(("go1", "mjx")) or name[0].isupper():
      envname = name  # registry passthrough (locomotion etc.)
    else:
      envname = "LeapCubeReorient" if "reorient" in nl else "LeapCubeRotateZAxis"
    return mjxhand.make_env(envname, batch, horizon)
  from brax import envs as brax_envs
  if backend == "generalized" and (linesearch is not None or "NANODISCO_BRAX_LS" in os.environ):
    from . import brax_fast
    brax_fast.install(linesearch)
  benv = brax_envs.create(name.split("#")[0], batch_size=batch, backend=backend)
  act_dim = benv.action_size
  obs0 = benv.reset(jax.random.PRNGKey(0)).obs
  flat_dim = int(obs0.shape[-1])

  import os as _os
  _oscale = float(_os.environ.get("OBS_SCALE", "1.0"))

  def augment(obs, phase):
    flat = obs.reshape((batch, -1)).astype(jnp.float32) / _oscale
    return jnp.concatenate([flat, phase[:, None]], axis=-1)

  def reset(rng):
    state = benv.reset(rng)
    phase = jnp.zeros((batch,), dtype=jnp.float32)
    return (state, phase), augment(state.obs, phase)

  def step(rng, carry, action):
    """action: (batch, act_dim) continuous in [-1,1]."""
    state, phase = carry
    new_state = benv.step(state, action)  # AutoResetWrapper handles resets
    done = new_state.done.astype(jnp.float32) > 0.5
    reward = new_state.reward.astype(jnp.float32)
    new_phase = jnp.mod(phase + 1.0 / horizon, 1.0)
    new_phase = jnp.where(done, jnp.zeros_like(phase), new_phase)
    return (new_state, new_phase), augment(new_state.obs, new_phase), reward, done.astype(jnp.float32)

  return {
      "name": name,
      "batch_size": batch,
      "act_dim": act_dim,
      "obs_dim": flat_dim + 1,
      "horizon": horizon,
      "reset": reset,
      "step": step,
      "continuous": True,
  }
