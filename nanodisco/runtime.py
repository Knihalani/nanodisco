"""Fused on-device rollout + learned-rule update runtime."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import agent as compact_agent
from . import rule as nano_rule
from .core import Adam


def select_action(rng, logits):
  return jax.random.categorical(rng, logits, axis=-1).astype(jnp.int32)


def make_train_step(env_step_impl, num_actions: int, rollout_len: int,
                    lr: float = 3e-3, pi_cost: float = 1.0,
                    y_cost: float = 1.0, z_cost: float = 1.0,
                    rule_impl=None):
  rule_impl = rule_impl or nano_rule

  """Build a statically compilable fused train step for an environment step fn.

  The rollout is inside the differentiated loss closure.  Consequently there is
  exactly one actor forward pass: the same scan activations produce behavior and
  are backpropagated through for learning.  There is no learner-only unroll,
  target-network unroll, replay serialization, or host round trip.
  """

  def train_step(carry, rng):
    def loss_fn(agent_params):
      def rollout_step(scan_carry, step_rng):
        env_state_t, obs_t, h_t = scan_carry
        out_t, new_h = compact_agent.forward(agent_params, h_t, obs_t, num_actions)
        action = select_action(step_rng, out_t["logits"])
        new_env_state, next_obs, reward, terminal = env_step_impl(step_rng, env_state_t, action)
        transition = {
            "action": action,
            "reward": reward,
            "terminal": terminal,
            "out": out_t,
        }
        new_h = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
        return (new_env_state, next_obs, new_h), transition

      scan_rngs = jax.random.split(rng, rollout_len)
      (new_env_state, final_obs, final_agent_state), traj = jax.lax.scan(
          rollout_step, (carry["env_state"], carry["obs"], carry["agent_state"]), scan_rngs, unroll=True
      )
      meta_out, new_memory = rule_impl.apply_rule(
          carry["rule_params"], carry["rule_memory"], traj["out"],
          traj["action"], traj["reward"], traj["terminal"])
      loss, logs = rule_impl.agent_loss(
          traj["out"], traj["action"], traj["reward"], meta_out,
          pi_cost=pi_cost, y_cost=y_cost, z_cost=z_cost)
      aux = (logs, new_memory, new_env_state, final_obs, final_agent_state, traj)
      return loss, aux

    (loss, (logs, new_memory, new_env_state, final_obs, final_agent_state, traj)), grads = (
        jax.value_and_grad(loss_fn, has_aux=True)(carry["agent_params"])
    )
    eff_lr = lr * (rule_impl.inner_lr_multiplier(carry["rule_params"]) if hasattr(rule_impl, "inner_lr_multiplier") else 1.0)
    grads = compact_agent.freeze_key_grads(grads)
    new_params, new_opt_state = Adam.update(
        carry["agent_params"], grads, carry["opt_state"], lr=eff_lr)
    new_carry = carry | {
        "env_state": new_env_state,
        "obs": final_obs,
        "agent_state": final_agent_state,
        "agent_params": new_params,
        "opt_state": new_opt_state,
        "rule_memory": new_memory,
    }
    logs = logs | {
        "reward": jnp.mean(traj["reward"]),
        "terminal": jnp.mean(traj["terminal"].astype(jnp.float32)),
    }
    return new_carry, logs

  return train_step


def make_eval_rollout(env_step_impl, num_actions: int, rollout_len: int):
  def eval_rollout(agent_params, agent_state, env_state, obs, rng):
    def rollout_step(scan_carry, step_rng):
      env_state_t, obs_t, h_t = scan_carry
      out_t, new_h = compact_agent.forward(agent_params, h_t, obs_t, num_actions)
      # Evaluation uses the modal action to measure policy quality without
      # sampling noise.
      action = jnp.argmax(out_t["logits"], axis=-1).astype(jnp.int32)
      new_env_state, next_obs, reward, terminal = env_step_impl(step_rng, env_state_t, action)
      new_h = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
      return (new_env_state, next_obs, new_h), (reward, terminal)

    (new_env_state, final_obs, final_h), xs = jax.lax.scan(
        rollout_step, (env_state, obs, agent_state), jax.random.split(rng, rollout_len)
    )
    return (new_env_state, final_obs, final_h), xs
  return eval_rollout
