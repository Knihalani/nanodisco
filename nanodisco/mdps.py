"""Procedurally generated finite MDPs with discrete actions.

The suite is meant for discovery, not as a final benchmark trick: every batch
lane can be a different finite MDP, with random transition structure, rewards,
and observation embeddings.  The update rule sees only ordinary episodic
transitions; exact optimal action-values can be computed externally for
low-variance validation because the finite model is known to the meta-learner.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp


def make_embed(rng, batch_size, num_states, obs_dim, embed_mode="unit"):
  """Observation embeddings.  `unit`: per-state unit Gaussian vectors (nearly
  orthogonal, easy key discrimination).  `concentrated`: dominant shared
  background component plus small per-state codes in a high-dimensional space,
  mimicking the input geometry of pixel/structured observations where pairwise
  cosine similarity concentrates — the regime that collapses naive random-
  projection memory keys.  Random per instance, so training over rotating
  instances cannot overfit to any particular embedding structure."""
  if embed_mode == "concentrated":
    # Shared background component common across the whole batch (shape (1,1,D)):
    # mirrors deployment on pixel/structured envs, where parallel copies of one
    # environment share frame/background statistics — so batch statistics can
    # cancel it, and discovery learns memory usage under exactly the geometry
    # where naive keys concentrate.  Per-instance unique codes keep the MDPs
    # themselves heterogeneous.
    shared = rng.normal(0.0, 1.0, size=(1, 1, obs_dim)).astype(np.float32) * 1.5
    unique = rng.normal(0.0, 1.0, size=(batch_size, num_states, obs_dim)).astype(np.float32) * 0.7
    return np.broadcast_to(shared, (batch_size, 1, obs_dim)) + unique
  embed = rng.normal(0.0, 1.0, size=(batch_size, num_states, obs_dim)).astype(np.float32)
  embed /= np.linalg.norm(embed, axis=-1, keepdims=True) + 1e-6
  return embed


def init(batch_size: int, num_states: int = 16, num_actions: int = 4,
         horizon: int = 20, obs_dim: int = 24, seed: int = 0,
         reward_density: float = 0.25, embed_mode: str = "unit"):
  rng = np.random.default_rng(seed)
  # Deterministic random transitions.  A mixture of permutation-like edges and
  # random shortcuts creates nontrivial long-horizon credit assignment while
  # remaining cheap integer indexing on GPU.
  base_perm = np.stack([rng.permutation(num_states) for _ in range(batch_size)])
  transition = np.empty((batch_size, num_states, num_actions), dtype=np.int32)
  for b in range(batch_size):
    for a in range(num_actions):
      if a == 0:
        transition[b, :, a] = base_perm[b]
      else:
        transition[b, :, a] = rng.integers(0, num_states, size=num_states)
  sparse = (rng.random((batch_size, num_states, num_actions)) < reward_density).astype(np.float32)
  reward = sparse * rng.normal(0.0, 1.0, size=(batch_size, num_states, num_actions)).astype(np.float32)
  reward += 0.02 * rng.normal(0.0, 1.0, size=(batch_size, num_states, num_actions)).astype(np.float32)
  embed = make_embed(rng, batch_size, num_states, obs_dim, embed_mode)
  return {
      "batch_size": batch_size,
      "num_states": num_states,
      "num_actions": num_actions,
      "horizon": horizon,
      "obs_dim": obs_dim + 1,
      "transition": jnp.array(transition),
      "transition_probs": None,
      "reward": jnp.array(reward),
      "reward_noise": 0.0,
      "embed": jnp.array(embed),
  }


def init_stochastic(batch_size: int, num_states: int = 16, num_actions: int = 4,
                    horizon: int = 20, obs_dim: int = 24, seed: int = 0,
                    embed_mode: str = "unit",
                    reward_density: float = 0.25, concentration: float = 2.0,
                    reward_noise: float = 0.0):
  """Finite MDPs with stochastic transitions and optional noisy rewards.

  Transition probabilities are random Dirichlet rows.  Small concentration
  produces a mixture of near-deterministic and genuinely stochastic actions,
  while exact expectations remain cheap because the state space is finite.
  """
  rng = np.random.default_rng(seed)
  alpha = concentration * np.ones(num_states, dtype=np.float32)
  probs = rng.dirichlet(alpha, size=(batch_size, num_states, num_actions)).astype(np.float32)
  sparse = (rng.random((batch_size, num_states, num_actions)) < reward_density).astype(np.float32)
  reward = sparse * rng.normal(0.0, 1.0, size=(batch_size, num_states, num_actions)).astype(np.float32)
  reward += 0.02 * rng.normal(0.0, 1.0, size=(batch_size, num_states, num_actions)).astype(np.float32)
  embed = make_embed(rng, batch_size, num_states, obs_dim, embed_mode)
  return {
      "batch_size": batch_size,
      "num_states": num_states,
      "num_actions": num_actions,
      "horizon": horizon,
      "obs_dim": obs_dim + 1,
      "transition": None,
      "transition_probs": jnp.array(probs),
      "reward": jnp.array(reward),
      "reward_noise": float(reward_noise),
      "embed": jnp.array(embed),
  }


def reset(rng, env):
  b = env["batch_size"]
  keys = jax.random.split(rng, b)
  state0 = jax.vmap(lambda k: jax.random.randint(k, (), 0, env["num_states"]))(keys).astype(jnp.int32)
  state = jnp.stack([state0, jnp.zeros_like(state0)], axis=-1)
  return state, render(state, env), jnp.zeros((b,), jnp.float32), jnp.zeros((b,), jnp.bool_)


def render(state, env):
  idx = jnp.arange(env["batch_size"])
  emb = env["embed"][idx, state[:, 0]]
  time = state[:, 1:2].astype(jnp.float32) / jnp.maximum(1, env["horizon"] - 1)
  return jnp.concatenate([emb, time], axis=-1)


def step(rng, state, action, env):
  idx = jnp.arange(env["batch_size"])
  reward = env["reward"][idx, state[:, 0], action]
  rng = rng if rng is not None else jax.random.PRNGKey(0)
  step_rng, noise_rng, reset_rng = jax.random.split(rng, 3)
  if env.get("transition_probs") is None:
    next_s = env["transition"][idx, state[:, 0], action]
  else:
    logits = jnp.log(env["transition_probs"] + 1e-12)
    next_s = jax.random.categorical(step_rng, logits[idx, state[:, 0], action], axis=-1).astype(jnp.int32)
  noise = env.get("reward_noise", 0.0)
  if not isinstance(noise, float) or noise != 0.0:
    reward = reward + noise * jax.random.normal(noise_rng, reward.shape, dtype=jnp.float32)
  next_t = state[:, 1] + 1
  terminal = next_t >= env["horizon"]

  keys = jax.random.split(reset_rng, state.shape[0])
  reset_s = jax.vmap(lambda k: jax.random.randint(k, (), 0, env["num_states"]))(keys).astype(jnp.int32)
  carry_s = jnp.where(terminal, reset_s, next_s)
  carry_t = jnp.where(terminal, jnp.zeros_like(next_t), next_t)
  carry = jnp.stack([carry_s, carry_t], axis=-1)
  return carry, render(carry, env), reward.astype(jnp.float32), terminal


def q_tables(env, gamma: float = 0.99):
  """Exact finite-horizon optimal Q/V tables, returned as numpy arrays.

  Shape [B,H,S,A] and [B,H,S].  Deterministic transitions keep this trivially
  cheap; stochastic finite MDPs can be supported later by replacing gather with
  an expectation over next states.
  """
  rew = np.array(env["reward"])
  b, s_count, a_count = rew.shape
  horizon = env["horizon"]
  q = np.zeros((b, horizon, s_count, a_count), dtype=np.float32)
  v = np.zeros((b, horizon, s_count), dtype=np.float32)
  if env.get("transition_probs") is None:
    trans = np.array(env["transition"])
    for t in range(horizon - 1, -1, -1):
      for bi in range(b):
        ns = trans[bi]
        if t + 1 < horizon:
          q[bi, t] = rew[bi] + gamma * v[bi, t + 1][ns]
        else:
          q[bi, t] = rew[bi]
        v[bi, t] = np.max(q[bi, t], axis=-1)
  else:
    probs = np.array(env["transition_probs"])
    for t in range(horizon - 1, -1, -1):
      q[:, t] = rew
      if t + 1 < horizon:
        q[:, t] += gamma * np.sum(probs * v[:, t + 1, None, None, :], axis=-1)
      v[:, t] = np.max(q[:, t], axis=-1)
  return q, v
