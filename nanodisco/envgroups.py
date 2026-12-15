"""Heterogeneous environment groups for scaled discovery.

Discovery across hundreds of distinct procedurally generated finite MDPs with
structurally diverse configurations: variable state counts, action counts,
horizons, reward density/noise, and transition stochasticity.  Scenarios are
grouped by the shape-determining config tuple (num_actions, horizon, states) so
each group can be vmapped with its own freshly initialized agent — matching
deployment, where a fresh agent is trained per environment.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from nanodisco import mdps, agent as compact_agent

# Shape groups spanning the deployment-relevant discrete-MDP space.  obs embed
# width is fixed at 16 so the agent input dim is constant; only the action count
# changes agent parameter shapes, while horizon changes scan length.
GROUP_CONFIGS = (
    {"name": "base16", "num_states": 16, "num_actions": 4, "horizon": 20},
    {"name": "chainlike", "num_states": 24, "num_actions": 4, "horizon": 30},
    {"name": "fewact", "num_states": 12, "num_actions": 2, "horizon": 15},
    {"name": "manyact", "num_states": 16, "num_actions": 8, "horizon": 20},
    {"name": "biglong", "num_states": 32, "num_actions": 4, "horizon": 40},
)

# High-dimensional concentrated-observation groups: same underlying MDP families,
# but observations carry a dominant shared background component in a wide space —
# the input geometry of pixel/structured environments, which collapses naive
# random-projection memory keys.  Training through these groups forces discovery
# to learn memory usage that survives concentration, generically: embeddings are
# freshly random per instance, so nothing can overfit to a particular game.
HIGHDIM_GROUPS = (
    {"name": "hidim", "num_states": 16, "num_actions": 4, "horizon": 20,
     "obs_dim": 160, "embed_mode": "concentrated"},
    {"name": "hidimlong", "num_states": 24, "num_actions": 4, "horizon": 30,
     "obs_dim": 160, "embed_mode": "concentrated"},
)

FAMILIES = ("det", "stoch", "noisy", "sparse", "sparse_noisy", "det_dense")


def _onehot_next(tr, batch, num_states, num_actions):
  # vectorized one-hot of deterministic next states (bitwise identical to the
  # former B*S*A Python loop)
  oh = np.zeros((batch, num_states, num_actions, num_states), dtype=np.float32)
  np.put_along_axis(oh, np.asarray(tr).reshape(batch, num_states, num_actions, 1).astype(np.int64), 1.0, axis=-1)
  return oh


def _det_to_probs(e, batch, num_states, num_actions):
  if e.get("transition") is not None:
    tr = np.array(e["transition"])
    oh = _onehot_next(tr, batch, num_states, num_actions)
    e["transition"] = None
    e["transition_probs"] = jnp.array(oh)
  return e

def make_one_env(family, seed, batch, num_states, num_actions, horizon, obs_dim=16, embed_mode="unit", chain_boost=0):
  if family == "det":
    e = mdps.init(batch, num_states=num_states, num_actions=num_actions, horizon=horizon,
                  obs_dim=obs_dim, seed=seed, embed_mode=embed_mode)
    tr = np.array(e["transition"])
    oh = _onehot_next(tr, batch, num_states, num_actions)
    e["transition"] = None
    e["transition_probs"] = jnp.array(oh)
  elif family == "det_dense":
    e = mdps.init(batch, num_states=num_states, num_actions=num_actions, horizon=horizon,
                  obs_dim=obs_dim, seed=seed, reward_density=0.7, embed_mode=embed_mode)
    tr = np.array(e["transition"])
    oh = _onehot_next(tr, batch, num_states, num_actions)
    e["transition"] = None
    e["transition_probs"] = jnp.array(oh)
  elif family == "stoch":
    e = mdps.init_stochastic(batch, num_states=num_states, num_actions=num_actions,
                             horizon=horizon, obs_dim=obs_dim, seed=seed,
                             concentration=2.0, reward_noise=0.0, embed_mode=embed_mode)
  elif family == "noisy":
    e = mdps.init_stochastic(batch, num_states=num_states, num_actions=num_actions,
                             horizon=horizon, obs_dim=obs_dim, seed=seed,
                             concentration=2.0, reward_noise=0.3, embed_mode=embed_mode)
  elif family == "sparse":
    e = mdps.init_stochastic(batch, num_states=num_states, num_actions=num_actions,
                             horizon=horizon, obs_dim=obs_dim, seed=seed,
                             concentration=1.0, reward_noise=0.15, reward_density=0.06, embed_mode=embed_mode)
  elif family == "goal":
    e = mdps.init_goal(batch, num_states, num_actions, horizon, 24, seed,
                       embed_mode=embed_mode, num_goals=1,
                       distractor_density=0.05, step_cost=0.0)
    return _det_to_probs(e, batch, num_states, num_actions)
  elif family == "goal_hard":
    e = mdps.init_goal(batch, num_states, num_actions, horizon, 24, seed,
                       embed_mode=embed_mode, num_goals=1,
                       distractor_density=0.1, step_cost=0.02)
    return _det_to_probs(e, batch, num_states, num_actions)
  elif family == "goal_stoch":
    return mdps.init_goal(batch, num_states, num_actions, horizon, 24, seed,
                          embed_mode=embed_mode, num_goals=2,
                          distractor_density=0.05, stochastic=True)


  elif family == "chain_easy":
    e = mdps.init_chain(batch, num_states, num_actions, horizon, obs_dim,
                        seed, embed_mode=embed_mode, chain_len=2 + (seed % 2), slip=0.0)
    return _det_to_probs(e, batch, num_states, num_actions)
  elif family == "chain":
    e = mdps.init_chain(batch, num_states, num_actions, horizon, obs_dim,
                        seed, embed_mode=embed_mode, chain_len=min(4 + (seed % 3) + chain_boost, 8), slip=0.0)
    return _det_to_probs(e, batch, num_states, num_actions)
  elif family == "chain_hard":
    e = mdps.init_chain(batch, num_states, num_actions, horizon, obs_dim,
                        seed, embed_mode=embed_mode, chain_len=min(6 + (seed % 3) + chain_boost, 9), slip=0.15)
    return _det_to_probs(e, batch, num_states, num_actions)

  else:  # sparse_noisy
    e = mdps.init_stochastic(batch, num_states=num_states, num_actions=num_actions,
                             horizon=horizon, obs_dim=obs_dim, seed=seed,
                             concentration=0.7, reward_noise=0.4, reward_density=0.05)
  return e


def make_group_batch(seed, group_cfg, scen, batch, families=None, obs_dim=16, chain_boost=0,
                     family_offset=0):
  """One shape-homogeneous group: `scen` scenario batches cycling families.

  family_offset shifts the cycle start; with scen < len(families) a fixed 0
  offset never samples the tail families, so callers rotate it.
  """
  families = families or FAMILIES
  env_list = []
  for i in range(scen):
    family = families[(i + family_offset) % len(families)]
    e = make_one_env(family, int(seed + 1000 * i), batch, group_cfg["num_states"],
                     group_cfg["num_actions"], group_cfg["horizon"],
                     group_cfg.get("obs_dim", obs_dim), group_cfg.get("embed_mode", "unit"), chain_boost=chain_boost)
    env_list.append(e)
  arrays = {"transition_probs": jnp.stack([e["transition_probs"] for e in env_list]),
            "reward": jnp.stack([e["reward"] for e in env_list]),
            "embed": jnp.stack([e["embed"] for e in env_list]),
            "reward_noise": jnp.array([e["reward_noise"] for e in env_list], dtype=jnp.float32)}
  qv = [mdps.q_tables(e) for e in env_list]  # once per env (was computed twice)
  qtab = jnp.stack([jnp.array(q) for q, _ in qv])
  vtab = jnp.stack([jnp.array(v) for _, v in qv])
  keys = jax.random.split(jax.random.PRNGKey(seed + 77), len(env_list))
  lst = [mdps.reset(keys[i], env_list[i])[:2] for i in range(len(env_list))]
  init_obs = (jnp.stack([x[0] for x in lst]), jnp.stack([x[1] for x in lst]))
  return arrays, qtab, vtab, init_obs


def init_agents_for_group(group_cfg, seeds, hidden=64, obs_dim=17):
  """Stacked per-scenario agent inits (leading axis = len(seeds)) for vmapping."""
  aps = [init_agent_for_group(group_cfg, seed=int(s), hidden=hidden, obs_dim=obs_dim) for s in seeds]
  return jax.tree.map(lambda *xs: jnp.stack(xs), *aps)


def init_agent_for_group(group_cfg, seed=0, hidden=64, obs_dim=17):
  odim = group_cfg.get("obs_dim", obs_dim - 1) + 1
  return compact_agent.init_params(jax.random.PRNGKey(seed), odim, group_cfg["num_actions"],
                                   hidden=hidden, latent=8, rank=8, torso=(48,),
                                   key_dim=32, key_mode=3, key_center=0)