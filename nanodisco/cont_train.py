"""Continuous-action inner training loop (deployment-matched).

Mirrors scan_online_inner_updates_adam_epochs_curve: environment rollout outside
the gradient computation, rule converts the rollout into probe-space targets,
agent distills them with cached-rollout epochs.  Actions are continuous Gaussian
samples; taken-action keys are encoded with the agent's act_enc so memory writes
land in the same continuous-action key space the probes query.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import agent_cont
from .core import Adam


def freeze_key_grads(grads):
  out = dict(grads)
  for name in ("key_obs", "act_enc", "time_code", "probe_delta", "base_probes", "probe_scale"):
    if name in out:
      out[name] = jax.tree.map(jnp.zeros_like, out[name])
  return out


def scan_online_inner_updates_cont(agent_params, opt_state, rule_params, rule_memory,
                                   env_step_impl, env_state, obs, agent_state, rngs,
                                   act_dim: int, hidden: int, inner_lr: float,
                                   validation_fn, epochs: int = 1,
                                   pi_cost: float = 1.0, y_cost: float = 1.0, z_cost: float = 1.0,
                                   validation_stride: int = 1):
  from . import rule_cont as rule_impl
  init = (agent_params, opt_state, env_state, obs, agent_state, rule_memory)

  def step(carry, scan_input):
    step_rngs, step_index = scan_input
    p, opt_state, env_state, obs, h, memory = carry

    def rollout_step(scan_carry, step_rng):
      env_state_t, obs_t, h_t = scan_carry
      out_t, new_h = agent_cont.forward(p, h_t, obs_t, act_dim)
      act_rng, env_rng = jax.random.split(step_rng)
      action = agent_cont.sample_action(p, out_t, act_rng)  # (B, act_dim) continuous
      new_env_state, next_obs, reward, terminal = env_step_impl(env_rng, env_state_t, action)
      new_h = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
      return (new_env_state, next_obs, new_h), (obs_t, out_t, action, reward, terminal)

    (new_env_state, final_obs, final_h), traj = jax.lax.scan(
        rollout_step, (env_state, obs, h), step_rngs)
    observations, outs, actions, rewards, terminal = traj

    # encode executed continuous actions into the memory key space (concat exact+smooth)
    taken_keys = jax.vmap(jax.vmap(agent_cont.encode_taken_key, in_axes=(None, 0, 0, 0)), in_axes=(None, 0, 0, 0))(
        p, outs["state_key"], outs["base_key"], actions)

    outs = dict(outs)
    outs["obs"] = observations  # expose raw observations to the rule (oracle diagnostics, obs-conditioned targets)
    outs_for_rule = jax.tree.map(jax.lax.stop_gradient, outs)
    meta_out, new_memory = rule_impl.apply_rule(
        rule_params, memory, outs_for_rule, actions, rewards, terminal, taken_keys=taken_keys)

    # kernel weights for the z-target mixing (same tau as the rule uses)
    tau = jnp.exp(jnp.clip(rule_params.get("kernel_tau", jnp.asarray(0.0, dtype=jnp.float32)), -4.0, 4.0)) + 1e-3
    weights = rule_impl.kernel_weights(actions, outs_for_rule["probes"], tau)

    def batch_loss(p_inner):
      def replay_step(h_t, inp):
        obs_t, terminal_t = inp
        out_t, new_h = agent_cont.forward(p_inner, h_t, obs_t, act_dim)
        new_h = jnp.where(terminal_t[:, None], jnp.zeros_like(new_h), new_h)
        return new_h, out_t
      _, replay_outs = jax.lax.scan(replay_step, h, (observations, terminal))
      loss, _ = rule_impl.agent_loss(
          replay_outs, actions, rewards, meta_out,
          pi_cost=pi_cost, y_cost=y_cost, z_cost=z_cost, backprop=False, weights=weights)
      return loss

    def epoch_step(carry_epoch, _):
      p_e, opt_e = carry_epoch
      loss, grads = jax.value_and_grad(batch_loss)(p_e)
      eff_lr = inner_lr * rule_impl.inner_lr_multiplier(rule_params)
      grads = freeze_key_grads(grads)
      p_e, opt_e = Adam.update(p_e, grads, opt_e, lr=eff_lr)
      return (p_e, opt_e), loss

    (p, opt_state), losses = jax.lax.scan(epoch_step, (p, opt_state), jnp.arange(epochs))
    do_validate = ((step_index % validation_stride) == 0) | (step_index == (rngs.shape[0] - 1))
    val = jax.lax.cond(do_validate, validation_fn, lambda x: jnp.nan, p)
    return (p, opt_state, new_env_state, final_obs, final_h, new_memory), (val, jnp.mean(losses))

  indices = jnp.arange(rngs.shape[0])
  return jax.lax.scan(step, init, (rngs, indices))
