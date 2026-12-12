"""Adapter exposing gymnax envs through the disco_rl jittable env-class interface."""

import jax
import jax.numpy as jnp
import gymnax


class GymnaxDiscoEnv:
  """Wraps a gymnax env to the interface BatchedJittableEnvironment expects:
  initial_state(rng), step(rng, state, action), is_terminal(state), reward(state),
  episode_reset(rng, state), render(state), num_actions.
  Reward/terminal are transition quantities in gymnax, so they are carried in the state.
  Observations are flattened to vectors for the upstream MLP agent.
  """

  def __init__(self, name):
    self._env, self._params = gymnax.make(name)
    self.num_actions = int(self._env.num_actions)

  def initial_state(self, rng):
    obs, st = self._env.reset_env(rng, self._params)
    return {
        "state": st,
        "obs": obs.reshape(-1).astype(jnp.float32),
        "reward": jnp.zeros((), dtype=jnp.float32),
        "terminal": jnp.zeros((), dtype=jnp.bool_),
    }

  def step(self, rng, state, action):
    key_step, key_reset = jax.random.split(rng)
    obs, st, reward, terminated, info = self._env.step_env(key_step, state["state"], action, self._params)
    truncated = self._env.is_truncated(st, self._params)
    done = jnp.logical_or(terminated, truncated)
    return {
        "state": st,
        "obs": obs.reshape(-1).astype(jnp.float32),
        "reward": reward.astype(jnp.float32),
        "terminal": done,
    }

  def is_terminal(self, state):
    return state["terminal"]

  def reward(self, state):
    return state["reward"]

  def episode_reset(self, rng, state):
    obs, st = self._env.reset_env(rng, self._params)
    return {"state": st, "obs": obs.reshape(-1).astype(jnp.float32), "reward": jnp.zeros((), dtype=jnp.float32), "terminal": jnp.zeros((), dtype=jnp.bool_)}

  def render(self, state):
    return state["obs"]


def _has_obs_arg(env):
    import inspect
    try:
        return len(inspect.signature(env.get_obs).parameters) >= 2
    except (TypeError, ValueError):
        return False
