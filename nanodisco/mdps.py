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


def init_goal(batch_size: int, num_states: int = 16, num_actions: int = 4,
              horizon: int = 20, obs_dim: int = 24, seed: int = 0,
              embed_mode: str = "unit", num_goals: int = 1,
              distractor_density: float = 0.0, step_cost: float = 0.0,
              concentration: float = 2.0, stochastic: bool = False):
  """Sparse delayed-reward navigation MDPs: a small number of treasure states
  pay +1 for any action taken while occupying them; every other (state, action)
  pair is barren apart from small distractor rewards and an optional step cost.
  Optimal behaviour is pure delayed credit assignment — navigate to the nearest
  treasure state through rewardless transitions and stay — which the ordinary
  immediate-reward families never require.  Instances are procedural and random
  in transitions, goal placement and distractors, so the family trains the
  general capability rather than any particular layout."""
  rng = np.random.default_rng(seed)
  if stochastic:
    alpha = concentration * np.ones(num_states, dtype=np.float32)
    probs = rng.dirichlet(alpha, size=(batch_size, num_states, num_actions)).astype(np.float32)
    transition, probs_out = None, jnp.array(probs)
  else:
    base_perm = np.stack([rng.permutation(num_states) for _ in range(batch_size)])
    transition = np.empty((batch_size, num_states, num_actions), dtype=np.int32)
    for b in range(batch_size):
      for a in range(num_actions):
        transition[b, :, a] = base_perm[b] if a == 0 else rng.integers(0, num_states, size=num_states)
    probs_out = None
  reward = np.zeros((batch_size, num_states, num_actions), dtype=np.float32)
  for b in range(batch_size):
    goals = rng.choice(num_states, size=min(num_goals, num_states), replace=False)
    reward[b, goals, :] = 1.0
    if distractor_density > 0:
      mask = (rng.random((num_states, num_actions)) < distractor_density)
      mask[goals, :] = False
      reward[b] += mask * rng.uniform(0.05, 0.25, size=(num_states, num_actions)).astype(np.float32)
    if step_cost > 0:
      reward[b] -= step_cost
      reward[b, goals, :] += step_cost  # treasure pays net positive
  embed = make_embed(rng, batch_size, num_states, obs_dim, embed_mode)
  return {
      "batch_size": batch_size,
      "num_states": num_states,
      "num_actions": num_actions,
      "horizon": horizon,
      "obs_dim": obs_dim + 1,
      "transition": jnp.array(transition) if transition is not None else None,
      "transition_probs": probs_out,
      "reward": jnp.array(reward),
      "reward_noise": 0.0,
      "embed": jnp.array(embed),
  }


def init_chain(batch_size: int, num_states: int = 16, num_actions: int = 4,
               horizon: int = 20, obs_dim: int = 24, seed: int = 0,
               embed_mode: str = "unit", chain_len: int = 6,
               slip: float = 0.0, scramble: bool = True):
  """Needle/chain MDPs with procedural DeepSea-like exploration structure.
  States 0..chain_len-1 form an ordered chain; action `fwd` (per-lane random)
  advances along the chain (with probability 1-slip), every other action resets
  to the start (or scrambles).  States beyond the chain are rewardless noise.
  Reward +1 exists only in the final chain state, which random play reaches
  with probability ~(1/num_actions)**chain_len per episode — genuinely sparse,
  temporally delayed credit assignment.  Everything about the instance (which
  action is forward, slip, chain length, embedding) is procedural and random,
  so the family trains general value-backpropagation along rewardless action
  sequences, never any particular layout."""
  rng = np.random.default_rng(seed)
  transition = np.empty((batch_size, num_states, num_actions), dtype=np.int32)
  fwd_action = rng.integers(0, num_actions, size=batch_size)
  for b in range(batch_size):
    for s in range(num_states):
      for a in range(num_actions):
        if a == fwd_action[b] and s < chain_len - 1:
          transition[b, s, a] = s + 1
        elif a == fwd_action[b] and s >= chain_len - 1:
          transition[b, s, a] = s  # absorbing tail
        else:
          transition[b, s, a] = 0  # any deviation resets to the chain start
  reward = np.zeros((batch_size, num_states, num_actions), dtype=np.float32)
  for b in range(batch_size):
    reward[b, chain_len - 1, fwd_action[b]] = 1.0  # only the precise final action pays
  embed = make_embed(rng, batch_size, num_states, obs_dim, embed_mode)
  env = {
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
  if slip > 0:
    # probabilistic forward motion: fraction slip of the forward mass falls back to start
    probs = np.zeros((batch_size, num_states, num_actions, num_states), dtype=np.float32)
    tr = np.array(transition)
    for b in range(batch_size):
      for s in range(num_states):
        for a in range(num_actions):
          probs[b, s, a, tr[b, s, a]] += 1.0
          if a == fwd_action[b] and s < chain_len - 1 and slip > 0:
            probs[b, s, a, tr[b, s, a]] -= slip
            probs[b, s, a, 0] += slip
    env["transition"] = None
    env["transition_probs"] = jnp.array(probs)
  return env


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


def step_noise(rng, env):
  """Every random draw of `step`; it depends only on rng, not on state or action.

  step(rng, s, a) == step_given_noise(step_noise(rng), s, a) bitwise, so a rollout
  can draw the noise for all T steps in one batched (vmapped) call before its scan
  (same keys, same bits) instead of running threefry inside every loop iteration."""
  rng = rng if rng is not None else jax.random.PRNGKey(0)
  step_rng, noise_rng, reset_rng = jax.random.split(rng, 3)
  out = {}
  if env.get("transition_probs") is not None:
    # jax.random.categorical(k, logits) == argmax(gumbel(k, logits.shape) + logits)
    out["gumbel"] = jax.random.gumbel(
        step_rng, (env["batch_size"], env["num_states"]), jnp.float32)
  noise = env.get("reward_noise", 0.0)
  if not isinstance(noise, float) or noise != 0.0:
    out["reward_noise"] = noise * jax.random.normal(noise_rng, (env["batch_size"],), dtype=jnp.float32)
  keys = jax.random.split(reset_rng, env["batch_size"])
  out["reset_s"] = jax.vmap(lambda k: jax.random.randint(k, (), 0, env["num_states"]))(keys).astype(jnp.int32)
  return out


def step_given_noise(noise_draws, state, action, env):
  idx = jnp.arange(env["batch_size"])
  reward = env["reward"][idx, state[:, 0], action]
  if env.get("transition_probs") is None:
    next_s = env["transition"][idx, state[:, 0], action]
  else:
    # log of the gathered rows only (elementwise, so identical to gathering the log table)
    logits = jnp.log(env["transition_probs"][idx, state[:, 0], action] + 1e-12)
    next_s = jnp.argmax(noise_draws["gumbel"] + logits, axis=-1).astype(jnp.int32)
  noise = env.get("reward_noise", 0.0)
  if not isinstance(noise, float) or noise != 0.0:
    reward = reward + noise_draws["reward_noise"]
  next_t = state[:, 1] + 1
  terminal = next_t >= env["horizon"]
  carry_s = jnp.where(terminal, noise_draws["reset_s"], next_s)
  carry_t = jnp.where(terminal, jnp.zeros_like(next_t), next_t)
  carry = jnp.stack([carry_s, carry_t], axis=-1)
  return carry, render(carry, env), reward.astype(jnp.float32), terminal


def step(rng, state, action, env):
  return step_given_noise(step_noise(rng, env), state, action, env)


class Stepper:
  """env_step_impl for `env` that also exposes the noise/dynamics split of `step`
  (rollouts that know the protocol hoist all random draws out of their scan)."""

  def __init__(self, env):
    self.env = env

  def __call__(self, rng, state, action):
    return step(rng, state, action, self.env)

  def noise(self, rng):
    return step_noise(rng, self.env)

  def given_noise(self, noise_draws, state, action):
    return step_given_noise(noise_draws, state, action, self.env)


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
