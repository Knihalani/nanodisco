"""Vectorized black-box discovery of update rules.

Meta-gradient discovery is expensive, memory-hungry, and biased by truncated
inner loops.  NanoDisco therefore also supports common-random-number evolution
strategies over the compact rule parameters.  Fitness is the thing we actually
care about: post-update environment return.  No differentiable surrogate or
higher-order inner-loop backpropagation is required.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import agent as compact_agent
from .meta_train import inner_update
from . import rule as nano_rule
from .core import Adam


def tree_randn(rng, tree):
  leaves, treedef = jax.tree_util.tree_flatten(tree)
  keys = jax.random.split(rng, len(leaves))
  noisy = [jax.random.normal(k, x.shape, dtype=x.dtype) for k, x in zip(keys, leaves)]
  return jax.tree_util.tree_unflatten(treedef, noisy)


def tree_add_scaled(tree, noise, scale):
  return jax.tree.map(lambda x, n: x + scale * n, tree, noise)


def centered_ranks(x):
  order = jnp.argsort(jnp.argsort(x))
  denom = jnp.maximum(x.shape[0] - 1, 1)
  return order.astype(jnp.float32) / denom - 0.5


def eval_return(agent_params, env_step_impl, env_state, obs, num_actions: int,
                hidden: int, rollout_len: int):
  def step(carry, step_rng):
    env_state_t, obs_t, h_t = carry
    out, new_h = compact_agent.forward(agent_params, h_t, obs_t, num_actions)
    action = jnp.argmax(out["logits"], axis=-1).astype(jnp.int32)
    new_env_state, next_obs, reward, terminal = env_step_impl(step_rng, env_state_t, action)
    return (new_env_state, next_obs, new_h), reward

  h0 = compact_agent.initial_state(obs.shape[0], hidden)
  rngs = jax.random.split(jax.random.PRNGKey(0), rollout_len)
  _, rewards = jax.lax.scan(step, (env_state, obs, h0), rngs)
  return jnp.mean(rewards)


def fitness(rule_params, env_step_impl, initial_agent_params, rule_memory,
            train_batches, valid_init, num_actions: int, hidden: int,
            rollout_len: int, inner_lr: float, inner_steps: int):
  agent_params = initial_agent_params
  memory = rule_memory
  for batch in train_batches[:inner_steps]:
    agent_params, memory = inner_update(
        agent_params, rule_params, memory, batch, num_actions, hidden, inner_lr)
  env_state, obs, _ = valid_init
  return eval_return(agent_params, env_step_impl, env_state, obs,
                     num_actions, hidden, rollout_len)


def make_fitness_fn(env_step_impl, num_actions: int, hidden: int, rollout_len: int,
                    inner_lr: float, inner_steps: int):
  def fn(rule_params, initial_agent_params, rule_memory, train_batches, valid_init):
    return fitness(rule_params, env_step_impl, initial_agent_params, rule_memory,
                   train_batches, valid_init, num_actions, hidden, rollout_len,
                   inner_lr, inner_steps)
  return fn


def es_step(rule_params, opt_state, fitness_fn, rng, noise_table,
            initial_agent_params, rule_memory, train_batches, valid_init,
            sigma=0.02, meta_lr=1e-2):
  """One antithetic OpenAI-ES generation.

  noise_table has a leading population dimension.  Positive and negative signs
  are both evaluated through common-random-number environment/data batches,
  sharply reducing fitness-comparison noise.
  """
  pop = jax.tree.leaves(noise_table)[0].shape[0]
  signs = jnp.where(jnp.arange(pop) % 2 == 0, 1.0, -1.0)

  def eval_one(sign, noise):
    candidate = tree_add_scaled(rule_params, noise, sigma * sign)
    return fitness_fn(candidate, initial_agent_params, rule_memory, train_batches, valid_init)

  fitnesses = jax.vmap(eval_one)(signs, noise_table)
  utilities = centered_ranks(fitnesses)


  # Written as an explicit tree map because Python identifiers cannot contain spaces.
  ascent_grad = jax.tree.map(
      lambda n: jnp.sum(utilities[(slice(None),) + (None,) * (n.ndim - 1)] * n, axis=0) / (pop * sigma),
      noise_table)
  descent_grad = jax.tree.map(lambda g: -g, ascent_grad)
  new_params, new_opt_state = Adam.update(rule_params, descent_grad, opt_state, lr=meta_lr)
  return new_params, new_opt_state, fitnesses, ascent_grad


def online_fitness_impl(rule_params, env_step_impl, initial_agent_params, rule_memory,
                        init_carry, rngs, num_actions: int, hidden: int,
                        rollout_len: int, inner_lr: float, inner_steps: int,
                        eval_len: int, pi_cost: float = 1.0,
                        y_cost: float = 1.0, z_cost: float = 1.0):
  del inner_steps  # length is carried by rngs; the scan compiles one body only
  env_state, obs = init_carry
  h0 = compact_agent.initial_state(obs.shape[0], hidden)
  init = (
      initial_agent_params,
      Adam.init(initial_agent_params),
      env_state,
      obs,
      h0,
      rule_memory,
  )

  def inner_step(carry, step_rngs):
    agent_params, opt_state, env_state, obs, h, memory = carry

    def loss_fn(p):
      def rollout_step(scan_carry, step_rng):
        env_state_t, obs_t, h_t = scan_carry
        out_t, new_h = compact_agent.forward(p, h_t, obs_t, num_actions)
        action = jax.random.categorical(step_rng, out_t["logits"], axis=-1).astype(jnp.int32)
        new_env_state, next_obs, reward, terminal = env_step_impl(step_rng, env_state_t, action)
        new_h = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
        return (new_env_state, next_obs, new_h), (out_t, action, reward, terminal)

      (new_env_state, final_obs, final_h), traj = jax.lax.scan(
          rollout_step, (env_state, obs, h), step_rngs)
      outs, actions, rewards, terminal = traj
      meta_out, new_memory = nano_rule.apply_rule(
          rule_params, memory, outs, actions, rewards, terminal)
      loss, _ = nano_rule.agent_loss(outs, actions, rewards, meta_out,
                         pi_cost=pi_cost, y_cost=y_cost, z_cost=z_cost)
      return loss, (new_env_state, final_obs, final_h, new_memory)

    (_, (new_env_state, new_obs, new_h, new_memory)), grads = jax.value_and_grad(
        loss_fn, has_aux=True)(agent_params)
    agent_params, opt_state = Adam.update(agent_params, grads, opt_state, lr=inner_lr)
    return (agent_params, opt_state, new_env_state, new_obs, new_h, new_memory), None

  (agent_params, _, env_state, obs, _, _), _ = jax.lax.scan(inner_step, init, rngs)
  return eval_return(agent_params, env_step_impl, env_state, obs,
                     num_actions, hidden, eval_len)


def make_online_fitness_fn(env_step_impl, num_actions: int, hidden: int,
                           rollout_len: int, inner_lr: float, inner_steps: int, eval_len: int,
                           pi_cost: float = 1.0, y_cost: float = 1.0, z_cost: float = 1.0):
  def fn(rule_params, initial_agent_params, rule_memory, init_carry, rngs):
    return online_fitness_impl(
        rule_params, env_step_impl, initial_agent_params, rule_memory,
        init_carry, rngs, num_actions, hidden, rollout_len, inner_lr, inner_steps, eval_len,
        pi_cost, y_cost, z_cost)
  return fn
