"""Vectorized Catch implemented directly over compact integer state.

Semantics match the reference Catch: move paddle left/stay/right, catch the
falling ball on the final row for +1, otherwise -1.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def init(batch_size: int, rows: int = 8, cols: int = 8):
  return {
      "batch_size": batch_size,
      "rows": rows,
      "cols": cols,
      "num_actions": 3,
  }


def reset(rng, env):
  b = env["batch_size"]
  keys = jax.random.split(rng, b)
  ball_x = jax.vmap(lambda k: jax.random.randint(k, (), 0, env["cols"]))(keys)
  state = jnp.stack([
      jnp.zeros((b,), jnp.int32),
      ball_x.astype(jnp.int32),
      jnp.full((b,), env["rows"] - 1, jnp.int32),
      jnp.full((b,), env["cols"] // 2, jnp.int32),
  ], axis=-1)
  return state, render(state, env), jnp.zeros((b,), jnp.float32), jnp.zeros((b,), jnp.bool_)


def render(state, env):
  rows, cols = env["rows"], env["cols"]
  yy = jnp.repeat(jnp.arange(rows), cols)
  xx = jnp.tile(jnp.arange(cols), rows)
  ball = (yy[None, :] == state[:, 0:1]) & (xx[None, :] == state[:, 1:2])
  paddle = (yy[None, :] == state[:, 2:3]) & (xx[None, :] == state[:, 3:4])
  return (ball | paddle).astype(jnp.float32).reshape((state.shape[0], rows * cols))


def step(rng, state, action, env):
  rows, cols = env["rows"], env["cols"]
  paddle_x = jnp.clip(state[:, 3] + action.astype(jnp.int32) - 1, 0, cols - 1)
  next_state = jnp.stack([state[:, 0] + 1, state[:, 1], state[:, 2], paddle_x], axis=-1)
  terminal = next_state[:, 0] == rows - 1
  reward = jnp.where(
      terminal,
      jnp.where(next_state[:, 1] == next_state[:, 3], 1.0, -1.0),
      0.0,
  ).astype(jnp.float32)

  # Immediate lifetime reset after terminal states, while still returning the
  # terminal transition to the learner.
  reset_rng = jax.random.split(rng if rng is not None else jax.random.PRNGKey(0), state.shape[0])
  reset_ball_x = jax.vmap(lambda k: jax.random.randint(k, (), 0, cols))(reset_rng)
  reset_state = jnp.stack([
      jnp.zeros_like(next_state[:, 0]),
      reset_ball_x.astype(jnp.int32),
      jnp.full_like(next_state[:, 2], rows - 1),
      jnp.full_like(next_state[:, 3], cols // 2),
  ], axis=-1)
  carry_state = jnp.where(terminal[:, None], reset_state, next_state)
  return carry_state, render(carry_state, env), reward, terminal
