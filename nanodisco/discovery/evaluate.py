"""Heldout evaluation of discovered update rules.

Exact optimal-policy regret curves (zero-hidden soft/hard plus true greedy modal
episodic regret) across deterministic, stochastic, and reward-noisy finite-MDP
distributions, against tuned REINFORCE and no-learning baselines starting from
the same initial agent.
"""
from __future__ import annotations

import time
import numpy as np
import jax
import jax.numpy as jnp

from nanodisco import mdps, agent as compact_agent, meta_train
from nanodisco.core import Adam
from nanodisco.meta_train import discounted_returns
from nanodisco.mdp_validate import zero_hidden_regret_soft_hard, modal_returns


def make_env(kind, seed, batch=32, num_states=16, num_actions=4, horizon=20, obs_dim=16):
  if kind == "det":
    e = mdps.init(batch, num_states=num_states, num_actions=num_actions, horizon=horizon, obs_dim=obs_dim, seed=seed)
    tr = np.array(e["transition"])
    oh = np.zeros((batch, num_states, num_actions, num_states), dtype=np.float32)
    for b in range(batch):
      for st in range(num_states):
        for a in range(num_actions):
          oh[b, st, a, tr[b, st, a]] = 1.0
    e["transition"] = None
    e["transition_probs"] = jnp.array(oh)
  elif kind == "stoch":
    e = mdps.init_stochastic(batch, num_states=num_states, num_actions=num_actions, horizon=horizon,
                             obs_dim=obs_dim, seed=seed, concentration=2.0, reward_noise=0.0)
  else:
    e = mdps.init_stochastic(batch, num_states=num_states, num_actions=num_actions, horizon=horizon,
                             obs_dim=obs_dim, seed=seed, concentration=2.0, reward_noise=0.3)
  return e


def valvec_fn(env, qtab, vtab, num_actions, hidden):
  def f(p):
    soft, hard = zero_hidden_regret_soft_hard(p, env, qtab, vtab, num_actions, hidden, stride=4)
    mr = modal_returns(p, env, num_actions, hidden)
    modal = jnp.mean(jnp.array(vtab)[:, 0, :] - mr)
    return jnp.stack([soft, hard, modal])
  return f


def eval_discovered(rule_params, rule_memory, agent_params, env, qtab, vtab,
                    rule_impl, inner_steps=150, inner_lr=1e-2, seed=0, y_cost=0.0, z_cost=0.0):
  num_actions = env["num_actions"]
  hidden = int(agent_params["gru_h"]["w"].shape[0])
  batch = env["batch_size"]

  def env_step(rng, state, action):
    return mdps.step(rng, state, action, env)
  rngs = jax.random.split(jax.random.PRNGKey(42000 + seed), (inner_steps, env["horizon"]))
  es, obs, _, _ = mdps.reset(jax.random.PRNGKey(43000 + seed), env)
  h = compact_agent.initial_state(batch, hidden)
  finals, vals = meta_train.scan_online_inner_updates_adam_curve_vec(
      agent_params, Adam.init(agent_params), rule_params, rule_memory, env_step, es, obs, h,
      rngs, num_actions, hidden, inner_lr, valvec_fn(env, qtab, vtab, num_actions, hidden),
      val_dim=3, y_cost=y_cost, z_cost=z_cost, inner_backprop=False, rule_impl=rule_impl,
      validation_stride=10)
  return np.array(vals), finals


def eval_pg(agent_params, env, qtab, vtab, inner_steps=150, lr=1e-2, seed=0):
  """Tuned REINFORCE with advantage normalization from the same initial agent."""
  num_actions = env["num_actions"]
  hidden = int(agent_params["gru_h"]["w"].shape[0])
  batch = env["batch_size"]

  def env_step(rng, state, action):
    return mdps.step(rng, state, action, env)
  es, obs, _, _ = mdps.reset(jax.random.PRNGKey(43000 + seed), env)
  h = compact_agent.initial_state(batch, hidden)
  vf = valvec_fn(env, qtab, vtab, num_actions, hidden)

  def train_step(carry, rng):
    p, opt, es, obs, h = carry
    def loss_fn(p):
      def step(c, k):
        es, obs, h = c
        out, nh = compact_agent.forward(p, h, obs, num_actions)
        act = jax.random.categorical(k, out["logits"], axis=-1).astype(jnp.int32)
        es2, obs2, r, term = env_step(k, es, act)
        nh = jnp.where(term[:, None], jnp.zeros_like(nh), nh)
        return (es2, obs2, nh), (out, act, r, term)
      (es2, obs2, h2), traj = jax.lax.scan(step, (es, obs, h), jax.random.split(rng, env["horizon"]))
      outs, acts, r, term = traj
      rets = discounted_returns(r, term)
      logp = jax.nn.log_softmax(outs["logits"], axis=-1)
      chosen = jnp.take_along_axis(logp, acts[..., None], axis=-1)[..., 0]
      adv = rets - jnp.mean(rets)
      adv = adv / (jnp.std(adv) + 1e-6)
      return -jnp.mean(chosen * jax.lax.stop_gradient(adv)), (es2, obs2, h2)
    (loss, (es2, obs2, h2)), g = jax.value_and_grad(loss_fn, has_aux=True)(p)
    p, opt = Adam.update(p, g, opt, lr=lr)
    return (p, opt, es2, obs2, h2), p
  scan_eval = jax.jit(lambda carry, rngs: jax.lax.scan(train_step, carry, rngs))
  rngs = jax.random.split(jax.random.PRNGKey(42000 + seed), inner_steps)
  carry = (agent_params, Adam.init(agent_params), es, obs, h)
  carry, ps = scan_eval(carry, rngs)
  rows = []
  for i in range(0, inner_steps, 10):
    rows.append(np.array(vf(jax.tree.map(lambda x: x[i], ps))))
  rows.append(np.array(vf(jax.tree.map(lambda x: x[-1], ps))))
  return np.array(rows)



def greedy_eval_catch(agent_params, env_single, rows=8, hidden=128, episodes=256):
  """Mean greedy return on Catch over fresh episodes."""
  from nanodisco import catch, agent as compact_agent
  keys = jax.random.split(jax.random.PRNGKey(999), episodes)

  def one(k):
    es, obs, _, _ = catch.reset(jax.random.split(k)[0], env_single)
    h = compact_agent.initial_state(1, hidden)

    def step(carry, _):
      es, obs, h = carry
      out, nh = compact_agent.forward(agent_params, h, obs, 3)
      act = jnp.argmax(out["logits"], axis=-1).astype(jnp.int32)
      es2, obs2, r, term = catch.step(None, es, act, env_single)
      nh = jnp.where(term[:, None], jnp.zeros_like(nh), nh)
      return (es2, obs2, nh), (r, term)
    (_, _, _), tr = jax.lax.scan(step, (es, obs, h), jnp.arange(rows))
    return jnp.sum(tr[0])
  return jnp.mean(jax.vmap(one)(keys))
