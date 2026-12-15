"""Compact meta-training of the learned update rule.

The meta-objective is intentionally simple: after a short sequence of inner
agent updates, the updated policy should assign higher probability to actions
with high reward-to-go.  The update rule itself remains unrestricted: it may
use or ignore policy-gradient-like structure, bootstrap through its reverse
memory, or invent different prediction semantics.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp

from . import agent as compact_agent
from . import rule as nano_rule
from .core import Adam, dense

# Unroll factor of the discrete fast-path rollout scan.  Bitwise-identical results; on the
# T4 proxy unroll=4 removes ~17% of kernels/step (loop-carry copies, counter/condition
# ops and per-iteration while-loop syncs), CPU-neutral within noise.  1 restores the rolled loop.
ROLLOUT_UNROLL = int(os.environ.get("ND_ROLLOUT_UNROLL", "4"))

FROZEN_DISCRETE = ("key_obs", "key_action", "time_code", "key_version", "key_gate", "key_src", "key_center")


def discounted_returns(rewards, terminal, gamma=0.99):
  def step(ret, inp):
    r, term = inp
    out = r + gamma * (1.0 - term.astype(r.dtype)) * ret
    return out, out
  zero = jnp.zeros_like(rewards[0])
  _, xs = jax.lax.scan(step, zero, (rewards, terminal), reverse=True, unroll=True)
  return xs


def unroll_batch(agent_params, observations, num_actions: int, hidden: int):
  batch = observations.shape[1]
  state = compact_agent.initial_state(batch, hidden)
  return compact_agent.unroll(agent_params, state, observations, num_actions)[0]


def _use_fast_path(rule_impl, inner_backprop):
  return (not inner_backprop) and not hasattr(rule_impl, "memory_policy_bias")


def _rollout_then_grad(p, rule_params, memory, env_step_impl, env_state, obs, h, step_rngs,
                       num_actions, rule_impl, pi_cost, y_cost, z_cost):
  """Exact restructuring of value_and_grad(loss_fn) for inner_backprop=False.

  Discrete actions are non-differentiable and rule inputs are stop-gradiented, so
  the loss depends on p only through the agent's replay of the (fixed) rollout
  observations.  The rollout therefore runs primal-only and computes just what
  action sampling needs (torso, GRU, policy logits); everything non-recurrent
  (heads, z mixing, memory keys, their backward and all weight gradients) is
  evaluated as single batched (T*B)-row ops afterwards, and the recurrence
  backward is the launch-minimal agent.gru_scan VJP seeded with the rollout's own
  hidden states.  Same RNG stream, same sampled actions, same chain rule.
  """
  # jax.random.categorical(key, logits) == argmax(gumbel(key, logits.shape) + logits):
  # draw all T gumbel tensors in one batched call before the scan (same bits).
  gumbels = jax.vmap(lambda k: jax.random.gumbel(k, (obs.shape[0], num_actions), jnp.float32))(step_rngs)
  # Envs exposing the noise/dynamics split (mdps.Stepper): draw every step's env
  # noise for the whole rollout in one batched call too (same keys, same bits).
  hoist_env = hasattr(env_step_impl, "noise") and hasattr(env_step_impl, "given_noise")
  env_in = jax.vmap(env_step_impl.noise)(step_rngs) if hoist_env else step_rngs

  def rollout_step(scan_carry, inp):
    env_in_t, gumbel_t = inp
    env_state_t, obs_t, h_t = scan_carry
    x_t, new_h = compact_agent.cell(p, h_t, obs_t)
    logits = compact_agent.policy_logits(p, x_t, new_h, num_actions)
    action = jnp.argmax(gumbel_t + logits, axis=-1).astype(jnp.int32)
    if hoist_env:
      new_env_state, next_obs, reward, terminal = env_step_impl.given_noise(env_in_t, env_state_t, action)
    else:
      new_env_state, next_obs, reward, terminal = env_step_impl(env_in_t, env_state_t, action)
    h_next = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
    return (new_env_state, next_obs, h_next), (obs_t, new_h, action, reward, terminal)

  (new_env_state, final_obs, final_h), traj = jax.lax.scan(
      rollout_step, (env_state, obs, h), (env_in, gumbels), unroll=ROLLOUT_UNROLL)
  observations, hs, actions, rewards, terminal = traj

  # Static zero loss weights (deployment uses y_cost=z_cost=0): those heads get
  # an exactly-zero gradient, so they are evaluated as aux (no backward) instead.
  prune = tuple(k for k, c in (("y", y_cost), ("z", z_cost)) if isinstance(c, (int, float)) and c == 0)

  def phi(p_inner):
    outs, x, _ = compact_agent.replay(p_inner, observations, h, terminal, num_actions, hint=hs)
    aux = compact_agent.keys(p_inner, x, observations, num_actions) if "key_obs" in p_inner else {}
    aux = dict(aux) | {k: outs[k] for k in prune}
    return {k: v for k, v in outs.items() if k not in prune}, aux

  outs, vjp_fn, aux = jax.vjp(phi, p, has_aux=True)
  outs_for_rule = jax.lax.stop_gradient(dict(outs) | aux)
  if getattr(rule_impl, "CE_PLAN", False) and getattr(rule_impl, "CE_NEED_OBS", False) and "key_obs" in p:
    # R35 CE descriptor (flag-gated, ND_CE_DESC=exact|oracle / ND_CE_DIAG): raw observations and
    # the agent's frozen key pre-activation key_obs(obs) with the phase clock zeroed (no gradient).
    ob = jax.lax.stop_gradient(observations)
    base = dense(ob.at[..., -1].set(0.0), jax.lax.stop_gradient(p["key_obs"]))
    outs_for_rule = dict(outs_for_rule) | {"ce_obs": ob, "ce_base": base}
  meta_out, new_memory = rule_impl.apply_rule(
      rule_params, memory, outs_for_rule, actions, rewards, terminal)
  pruned = {k: outs_for_rule[k] for k in prune}
  loss, g_outs = jax.value_and_grad(lambda o: rule_impl.agent_loss(
      dict(o) | pruned, actions, rewards, meta_out, pi_cost=pi_cost, y_cost=y_cost, z_cost=z_cost,
      backprop=True)[0])(outs)
  (grads,) = vjp_fn(g_outs)
  return loss, grads, (new_env_state, final_obs, final_h, new_memory)


def inner_update(agent_params, rule_params, rule_memory, batch, num_actions: int,
                 hidden: int, inner_lr: float):
  def loss_fn(p):
    agent_out = unroll_batch(p, batch["observations"], num_actions, hidden)
    meta_out, new_memory = nano_rule.apply_rule(
        rule_params, rule_memory, agent_out, batch["actions"], batch["rewards"], batch["terminal"])
    loss, _ = nano_rule.agent_loss(agent_out, batch["actions"], batch["rewards"], meta_out, backprop=True)
    return loss, new_memory

  (_, new_memory), grads = jax.value_and_grad(loss_fn, has_aux=True)(agent_params)
  # Plain clipped SGD keeps the meta-gradient cheap and avoids learning a
  # dependence on Adam's second-moment state.
  def upd(p, g):
    return p - inner_lr * jnp.clip(g, -1.0, 1.0)
  return jax.tree.map(upd, agent_params, grads), new_memory


def inner_update_adam(agent_params, opt_state, rule_params, rule_memory, batch,
                      num_actions: int, hidden: int, inner_lr: float,
                      pi_cost: float = 1.0, y_cost: float = 1.0, z_cost: float = 1.0):
  def loss_fn(p):
    agent_out = unroll_batch(p, batch["observations"], num_actions, hidden)
    meta_out, new_memory = nano_rule.apply_rule(
        rule_params, rule_memory, agent_out, batch["actions"], batch["rewards"], batch["terminal"])
    loss, _ = nano_rule.agent_loss(agent_out, batch["actions"], batch["rewards"], meta_out,
                         pi_cost=pi_cost, y_cost=y_cost, z_cost=z_cost, backprop=True)
    return loss, new_memory

  (_, new_memory), grads = jax.value_and_grad(loss_fn, has_aux=True)(agent_params)
  agent_params, opt_state = Adam.update(agent_params, grads, opt_state, lr=inner_lr)
  return agent_params, opt_state, new_memory


def scan_online_inner_updates_adam(agent_params, opt_state, rule_params, rule_memory,
                                   env_step_impl, env_state, obs, agent_state, rngs,
                                   num_actions: int, hidden: int, inner_lr: float,
                                   pi_cost: float = 1.0, y_cost: float = 1.0, z_cost: float = 1.0,
                                   inner_backprop: bool = True, rule_impl=None):
  """Differentiable online inner training over contiguous environment rollouts.

  This matches deployment: every inner update consumes the next rollout, carries
  environment/recurrent state forward, and uses the same Adam optimizer state.
  Scanning the update keeps compilation linear rather than exponential in horizon.
  """
  rule_impl = rule_impl or nano_rule
  init = (agent_params, opt_state, env_state, obs, agent_state, rule_memory)

  def step(carry, step_rngs):
    p, opt_state, env_state, obs, h, memory = carry

    def loss_fn(p_inner):
      def rollout_step(scan_carry, step_rng):
        env_state_t, obs_t, h_t = scan_carry
        out_t, new_h = compact_agent.forward(p_inner, h_t, obs_t, num_actions)
        if hasattr(rule_impl, "memory_policy_bias"):
          bias = rule_impl.memory_policy_bias(rule_params, memory, out_t)
          out_t = dict(out_t) | {"logits": out_t["logits"] + bias}
        action = jax.random.categorical(step_rng, out_t["logits"], axis=-1).astype(jnp.int32)
        new_env_state, next_obs, reward, terminal = env_step_impl(step_rng, env_state_t, action)
        new_h = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
        return (new_env_state, next_obs, new_h), (out_t, action, reward, terminal)

      (new_env_state, final_obs, final_h), traj = jax.lax.scan(
          rollout_step, (env_state, obs, h), step_rngs)
      outs, actions, rewards, terminal = traj
      outs_for_rule = outs if inner_backprop else jax.tree.map(jax.lax.stop_gradient, outs)
      meta_out, new_memory = rule_impl.apply_rule(
          rule_params, memory, outs_for_rule, actions, rewards, terminal)
      loss, _ = rule_impl.agent_loss(
          outs, actions, rewards, meta_out,
          pi_cost=pi_cost, y_cost=y_cost, z_cost=z_cost, backprop=True)
      return loss, (new_env_state, final_obs, final_h, new_memory)

    if _use_fast_path(rule_impl, inner_backprop):
      _, grads, (new_env_state, new_obs, new_h, new_memory) = _rollout_then_grad(
          p, rule_params, memory, env_step_impl, env_state, obs, h, step_rngs,
          num_actions, rule_impl, pi_cost, y_cost, z_cost)
    else:
      (_, (new_env_state, new_obs, new_h, new_memory)), grads = jax.value_and_grad(
          loss_fn, has_aux=True)(p)
    eff_lr = inner_lr * (rule_impl.inner_lr_multiplier(rule_params) if hasattr(rule_impl, "inner_lr_multiplier") else 1.0)
    grads = compact_agent.freeze_key_grads(grads)
    p, opt_state = Adam.update(p, grads, opt_state, lr=eff_lr)
    return (p, opt_state, new_env_state, new_obs, new_h, new_memory), None

  return jax.lax.scan(step, init, rngs)[0]


def scan_online_inner_updates_adam_curve(agent_params, opt_state, rule_params, rule_memory,
                                         env_step_impl, env_state, obs, agent_state, rngs,
                                         num_actions: int, hidden: int, inner_lr: float,
                                         validation_fn,
                                         pi_cost: float = 1.0, y_cost: float = 1.0, z_cost: float = 1.0,
                                         inner_backprop: bool = True, rule_impl=None,
                                         validation_stride: int = 1,
                                         step_offset: int = 0, total_steps: int | None = None):
  """Online inner training while emitting an exact validation score each update.

  Endpoint-only meta-objectives reward fast-then-unstable learning.  The scalar
  curve is tiny compared with carrying parameter snapshots, so black-box and
  gradient meta-learners can optimize the whole learning trajectory directly.

  Exact continuation (successive halving over K): the returned carry
  ``(p, opt_state, env_state, obs, h, memory)`` can be passed back in as
  (agent_params, opt_state, env_state, obs, agent_state, rule_memory) with
  ``rngs`` = the next slice of the same full-length rng array,
  ``step_offset`` = number of steps already taken and ``total_steps`` = the
  length of the straight run being emulated.  The carry is then bitwise the
  straight run's; the emitted curve equals the straight run's slice except
  that a segment run also validates its own last step (step_offset+n-1), which
  the caller masks to NaN when stitching unless it is a stride multiple.
  Defaults (0, None) are the original behaviour.
  """
  rule_impl = rule_impl or nano_rule
  init = (agent_params, opt_state, env_state, obs, agent_state, rule_memory)
  last_index = (rngs.shape[0] - 1) if total_steps is None else (int(total_steps) - 1)
  if total_steps is not None and step_offset + rngs.shape[0] > int(total_steps):
    raise ValueError("segment runs past total_steps")

  def step(carry, scan_input):
    step_rngs, step_index = scan_input
    p, opt_state, env_state, obs, h, memory = carry

    def loss_fn(p_inner):
      def rollout_step(scan_carry, step_rng):
        env_state_t, obs_t, h_t = scan_carry
        out_t, new_h = compact_agent.forward(p_inner, h_t, obs_t, num_actions)
        if hasattr(rule_impl, "memory_policy_bias"):
          bias = rule_impl.memory_policy_bias(rule_params, memory, out_t)
          out_t = dict(out_t) | {"logits": out_t["logits"] + bias}
        action = jax.random.categorical(step_rng, out_t["logits"], axis=-1).astype(jnp.int32)
        new_env_state, next_obs, reward, terminal = env_step_impl(step_rng, env_state_t, action)
        new_h = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
        return (new_env_state, next_obs, new_h), (out_t, action, reward, terminal)

      (new_env_state, final_obs, final_h), traj = jax.lax.scan(
          rollout_step, (env_state, obs, h), step_rngs)
      outs, actions, rewards, terminal = traj
      outs_for_rule = outs if inner_backprop else jax.tree.map(jax.lax.stop_gradient, outs)
      meta_out, new_memory = rule_impl.apply_rule(
          rule_params, memory, outs_for_rule, actions, rewards, terminal)
      loss, _ = rule_impl.agent_loss(
          outs, actions, rewards, meta_out,
          pi_cost=pi_cost, y_cost=y_cost, z_cost=z_cost, backprop=True)
      return loss, (new_env_state, final_obs, final_h, new_memory)

    if _use_fast_path(rule_impl, inner_backprop):
      _, grads, (new_env_state, new_obs, new_h, new_memory) = _rollout_then_grad(
          p, rule_params, memory, env_step_impl, env_state, obs, h, step_rngs,
          num_actions, rule_impl, pi_cost, y_cost, z_cost)
    else:
      (_, (new_env_state, new_obs, new_h, new_memory)), grads = jax.value_and_grad(
          loss_fn, has_aux=True)(p)
    eff_lr = inner_lr * (rule_impl.inner_lr_multiplier(rule_params) if hasattr(rule_impl, "inner_lr_multiplier") else 1.0)
    grads = compact_agent.freeze_key_grads(grads)
    p, opt_state = Adam.update(p, grads, opt_state, lr=eff_lr)
    do_validate = ((step_index % validation_stride) == 0) | (step_index == last_index)
    val = jax.lax.cond(do_validate, validation_fn, lambda x: jnp.nan, p)
    return (p, opt_state, new_env_state, new_obs, new_h, new_memory), val

  indices = jnp.arange(rngs.shape[0])
  if step_offset:
    indices = indices + int(step_offset)
  return jax.lax.scan(step, init, (rngs, indices))


def validation_indices(inner_steps: int, validation_stride: int):
  """Static update indices at which the *_curve scans emit a (non-NaN) validation score."""
  return [i for i in range(inner_steps) if i % validation_stride == 0 or i == inner_steps - 1]


def scan_online_inner_updates_adam_snapshots(agent_params, opt_state, rule_params, rule_memory,
                                             env_step_impl, env_state, obs, agent_state, rngs,
                                             num_actions: int, hidden: int, inner_lr: float,
                                             pi_cost: float = 1.0, y_cost: float = 1.0, z_cost: float = 1.0,
                                             rule_impl=None, validation_stride: int = 1):
  """Training half of scan_online_inner_updates_adam_curve without in-loop validation.

  Instead of a lax.cond(validate) inside the scan, the agent parameters at every
  validation index are written into a carried snapshot buffer (row V is a dump
  row for non-validation steps), so the caller can score ALL snapshots with one
  batched (vmapped) evaluation after the scan.  Same update arithmetic as the
  curve scan (fast path, Adam without frozen-leaf skipping), so snapshot k equals
  the p that the curve scan validates at validation_indices(...)[k].
  Returns (final_carry, snapshots) with snapshots leaves shaped [V, ...].
  """
  rule_impl = rule_impl or nano_rule
  if not _use_fast_path(rule_impl, False):
    raise ValueError("snapshot scan supports the inner_backprop=False fast path only")
  n = rngs.shape[0]
  vidx = validation_indices(n, validation_stride)
  slot_of = [len(vidx)] * n
  for k, i in enumerate(vidx):
    slot_of[i] = k
  slot_of = jnp.asarray(slot_of, dtype=jnp.int32)
  snaps = jax.tree.map(lambda x: jnp.zeros((len(vidx) + 1,) + x.shape, x.dtype), agent_params)
  init = (agent_params, opt_state, env_state, obs, agent_state, rule_memory, snaps)

  def step(carry, scan_input):
    step_rngs, slot = scan_input
    p, opt_state, env_state, obs, h, memory, snaps = carry
    _, grads, (new_env_state, new_obs, new_h, new_memory) = _rollout_then_grad(
        p, rule_params, memory, env_step_impl, env_state, obs, h, step_rngs,
        num_actions, rule_impl, pi_cost, y_cost, z_cost)
    eff_lr = inner_lr * (rule_impl.inner_lr_multiplier(rule_params) if hasattr(rule_impl, "inner_lr_multiplier") else 1.0)
    grads = compact_agent.freeze_key_grads(grads)
    p, opt_state = Adam.update(p, grads, opt_state, lr=eff_lr)
    snaps = jax.tree.map(lambda b, x: jax.lax.dynamic_update_index_in_dim(b, x, slot, 0), snaps, p)
    return (p, opt_state, new_env_state, new_obs, new_h, new_memory, snaps), None

  final, _ = jax.lax.scan(step, init, (rngs, slot_of))
  snaps = jax.tree.map(lambda b: b[:-1], final[-1])
  return final[:-1], snaps


def scan_online_inner_updates_adam_curve_vec(agent_params, opt_state, rule_params, rule_memory,
                                         env_step_impl, env_state, obs, agent_state, rngs,
                                         num_actions: int, hidden: int, inner_lr: float,
                                         validation_fn, val_dim: int,
                                         pi_cost: float = 1.0, y_cost: float = 1.0, z_cost: float = 1.0,
                                         inner_backprop: bool = True, rule_impl=None,
                                         validation_stride: int = 1, extra_validation=()):
  """Same as scan_online_inner_updates_adam_curve, but validation_fn returns a fixed-size vector.

  extra_validation: additional static update indices to validate at (besides the
  stride and the last step).  Training never depends on the scan length and the
  rng split is prefix-stable, so validating a K-step run at index k-1 gives the
  final score of the k-step run: one K300 scan can report K150 too."""
  rule_impl = rule_impl or nano_rule
  init = (agent_params, opt_state, env_state, obs, agent_state, rule_memory)

  def step(carry, scan_input):
    step_rngs, step_index = scan_input
    p, opt_state, env_state, obs, h, memory = carry

    def loss_fn(p_inner):
      def rollout_step(scan_carry, step_rng):
        env_state_t, obs_t, h_t = scan_carry
        out_t, new_h = compact_agent.forward(p_inner, h_t, obs_t, num_actions)
        if hasattr(rule_impl, "memory_policy_bias"):
          bias = rule_impl.memory_policy_bias(rule_params, memory, out_t)
          out_t = dict(out_t) | {"logits": out_t["logits"] + bias}
        action = jax.random.categorical(step_rng, out_t["logits"], axis=-1).astype(jnp.int32)
        new_env_state, next_obs, reward, terminal = env_step_impl(step_rng, env_state_t, action)
        new_h = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
        return (new_env_state, next_obs, new_h), (out_t, action, reward, terminal)

      (new_env_state, final_obs, final_h), traj = jax.lax.scan(
          rollout_step, (env_state, obs, h), step_rngs)
      outs, actions, rewards, terminal = traj
      outs_for_rule = outs if inner_backprop else jax.tree.map(jax.lax.stop_gradient, outs)
      meta_out, new_memory = rule_impl.apply_rule(
          rule_params, memory, outs_for_rule, actions, rewards, terminal)
      loss, _ = rule_impl.agent_loss(
          outs, actions, rewards, meta_out,
          pi_cost=pi_cost, y_cost=y_cost, z_cost=z_cost, backprop=True)
      return loss, (new_env_state, final_obs, final_h, new_memory)

    if _use_fast_path(rule_impl, inner_backprop):
      _, grads, (new_env_state, new_obs, new_h, new_memory) = _rollout_then_grad(
          p, rule_params, memory, env_step_impl, env_state, obs, h, step_rngs,
          num_actions, rule_impl, pi_cost, y_cost, z_cost)
    else:
      (_, (new_env_state, new_obs, new_h, new_memory)), grads = jax.value_and_grad(
          loss_fn, has_aux=True)(p)
    eff_lr = inner_lr * (rule_impl.inner_lr_multiplier(rule_params) if hasattr(rule_impl, "inner_lr_multiplier") else 1.0)
    grads = compact_agent.freeze_key_grads(grads)
    p, opt_state = Adam.update(p, grads, opt_state, lr=eff_lr, frozen=FROZEN_DISCRETE)
    do_validate = ((step_index % validation_stride) == 0) | (step_index == (rngs.shape[0] - 1))
    for extra in extra_validation:
      do_validate = do_validate | (step_index == int(extra))
    val = jax.lax.cond(do_validate, validation_fn, lambda x: jnp.full((val_dim,), jnp.nan), p)
    return (p, opt_state, new_env_state, new_obs, new_h, new_memory), val

  indices = jnp.arange(rngs.shape[0])
  return jax.lax.scan(step, init, (rngs, indices))


def scan_online_inner_updates_adam_curve_loss(agent_params, opt_state, rule_params, rule_memory,
                                         env_step_impl, env_state, obs, agent_state, rngs,
                                         num_actions: int, hidden: int, inner_lr: float,
                                         validation_fn,
                                         pi_cost: float = 1.0, y_cost: float = 1.0, z_cost: float = 1.0,
                                         inner_backprop: bool = True, rule_impl=None,
                                         validation_stride: int = 1):
  """Curve scan that also emits inner distillation loss for diagnostics."""
  rule_impl = rule_impl or nano_rule
  init = (agent_params, opt_state, env_state, obs, agent_state, rule_memory)
  def step(carry, scan_input):
    step_rngs, step_index = scan_input
    p, opt_state, env_state, obs, h, memory = carry
    def loss_fn(p_inner):
      def rollout_step(scan_carry, step_rng):
        env_state_t, obs_t, h_t = scan_carry
        out_t, new_h = compact_agent.forward(p_inner, h_t, obs_t, num_actions)
        if hasattr(rule_impl, "memory_policy_bias"):
          bias = rule_impl.memory_policy_bias(rule_params, memory, out_t)
          out_t = dict(out_t) | {"logits": out_t["logits"] + bias}
        action = jax.random.categorical(step_rng, out_t["logits"], axis=-1).astype(jnp.int32)
        new_env_state, next_obs, reward, terminal = env_step_impl(step_rng, env_state_t, action)
        new_h = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
        return (new_env_state, next_obs, new_h), (out_t, action, reward, terminal)
      (new_env_state, final_obs, final_h), traj = jax.lax.scan(
          rollout_step, (env_state, obs, h), step_rngs)
      outs, actions, rewards, terminal = traj
      outs_for_rule = outs if inner_backprop else jax.tree.map(jax.lax.stop_gradient, outs)
      meta_out, new_memory = rule_impl.apply_rule(
          rule_params, memory, outs_for_rule, actions, rewards, terminal)
      loss, _ = rule_impl.agent_loss(
          outs, actions, rewards, meta_out,
          pi_cost=pi_cost, y_cost=y_cost, z_cost=z_cost, backprop=True)
      return loss, (new_env_state, final_obs, final_h, new_memory)
    if _use_fast_path(rule_impl, inner_backprop):
      inner_loss, grads, (new_env_state, new_obs, new_h, new_memory) = _rollout_then_grad(
          p, rule_params, memory, env_step_impl, env_state, obs, h, step_rngs,
          num_actions, rule_impl, pi_cost, y_cost, z_cost)
    else:
      (inner_loss, (new_env_state, new_obs, new_h, new_memory)), grads = jax.value_and_grad(
          loss_fn, has_aux=True)(p)
    eff_lr = inner_lr * (rule_impl.inner_lr_multiplier(rule_params) if hasattr(rule_impl, "inner_lr_multiplier") else 1.0)
    grads = compact_agent.freeze_key_grads(grads)
    p, opt_state = Adam.update(p, grads, opt_state, lr=eff_lr)
    do_validate = ((step_index % validation_stride) == 0) | (step_index == (rngs.shape[0] - 1))
    val = jax.lax.cond(do_validate, validation_fn, lambda x: jnp.nan, p)
    return (p, opt_state, new_env_state, new_obs, new_h, new_memory), (val, inner_loss)
  indices = jnp.arange(rngs.shape[0])
  return jax.lax.scan(step, init, (rngs, indices))


def scan_online_inner_updates_adam_epochs_curve(agent_params, opt_state, rule_params, rule_memory,
                                                env_step_impl, env_state, obs, agent_state, rngs,
                                                num_actions: int, hidden: int, inner_lr: float,
                                                validation_fn, epochs: int = 1,
                                                pi_cost: float = 1.0, y_cost: float = 1.0, z_cost: float = 1.0,
                                                rule_impl=None, validation_stride: int = 1):
  """Deployment online training with cached-rollout distillation epochs.

  The environment rollout is outside the gradient computation.  Discrete actions
  are non-differentiable anyway, so including environment dynamics in the inner
  tangent computation is pure waste.  After the rule converts the rollout into
  targets, the agent can perform one or more small supervised epochs on that
  cached transition batch without paying further environment or memory cost.
  """
  rule_impl = rule_impl or nano_rule
  init = (agent_params, opt_state, env_state, obs, agent_state, rule_memory)

  def step(carry, scan_input):
    step_rngs, step_index = scan_input
    p, opt_state, env_state, obs, h, memory = carry

    def rollout_step(scan_carry, step_rng):
      env_state_t, obs_t, h_t = scan_carry
      out_t, new_h = compact_agent.forward(p, h_t, obs_t, num_actions)
      if hasattr(rule_impl, "memory_policy_bias"):
        bias = rule_impl.memory_policy_bias(rule_params, memory, out_t)
        out_t = dict(out_t) | {"logits": out_t["logits"] + bias}
      action = jax.random.categorical(step_rng, out_t["logits"], axis=-1).astype(jnp.int32)
      new_env_state, next_obs, reward, terminal = env_step_impl(step_rng, env_state_t, action)
      new_h = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
      return (new_env_state, next_obs, new_h), (obs_t, out_t, action, reward, terminal)

    (new_env_state, final_obs, final_h), traj = jax.lax.scan(
        rollout_step, (env_state, obs, h), step_rngs)
    observations, outs, actions, rewards, terminal = traj
    outs_for_rule = jax.tree.map(jax.lax.stop_gradient, outs)
    meta_out, new_memory = rule_impl.apply_rule(
        rule_params, memory, outs_for_rule, actions, rewards, terminal)

    def batch_loss(p_inner):
      def replay_step(h_t, inp):
        obs_t, terminal_t = inp
        out_t, new_h = compact_agent.forward(p_inner, h_t, obs_t, num_actions)
        if hasattr(rule_impl, "memory_policy_bias"):
          bias = rule_impl.memory_policy_bias(rule_params, memory, out_t)
          out_t = dict(out_t) | {"logits": out_t["logits"] + bias}
        new_h = jnp.where(terminal_t[:, None], jnp.zeros_like(new_h), new_h)
        return new_h, out_t
      _, replay_outs = jax.lax.scan(replay_step, h, (observations, terminal))
      loss, _ = rule_impl.agent_loss(
          replay_outs, actions, rewards, meta_out,
          pi_cost=pi_cost, y_cost=y_cost, z_cost=z_cost, backprop=False)
      return loss

    def epoch_step(carry_epoch, _):
      p_e, opt_e = carry_epoch
      loss, grads = jax.value_and_grad(batch_loss)(p_e)
      eff_lr = inner_lr * (rule_impl.inner_lr_multiplier(rule_params) if hasattr(rule_impl, "inner_lr_multiplier") else 1.0)
      grads = compact_agent.freeze_key_grads(grads)
      p_e, opt_e = Adam.update(p_e, grads, opt_e, lr=eff_lr)
      return (p_e, opt_e), loss

    (p, opt_state), losses = jax.lax.scan(epoch_step, (p, opt_state), jnp.arange(epochs))
    do_validate = ((step_index % validation_stride) == 0) | (step_index == (rngs.shape[0] - 1))
    val = jax.lax.cond(do_validate, validation_fn, lambda x: jnp.nan, p)
    return (p, opt_state, new_env_state, final_obs, final_h, new_memory), (val, jnp.mean(losses))

  indices = jnp.arange(rngs.shape[0])
  return jax.lax.scan(step, init, (rngs, indices))


def scan_inner_updates_adam(agent_params, opt_state, rule_params, rule_memory, train_batches,
                            num_actions: int, hidden: int, inner_lr: float,
                            pi_cost: float = 1.0, y_cost: float = 1.0, z_cost: float = 1.0):
  def step(carry, batch):
    p, opt_state, memory = carry
    p, opt_state, memory = inner_update_adam(
        p, opt_state, rule_params, memory, batch, num_actions, hidden, inner_lr,
        pi_cost, y_cost, z_cost)
    return (p, opt_state, memory), None

  (agent_params, opt_state, rule_memory), _ = jax.lax.scan(
      step, (agent_params, opt_state, rule_memory), train_batches)
  return agent_params, opt_state, rule_memory


def validation_loss(agent_params, valid_batch, num_actions: int, hidden: int, gamma=0.99):
  out = unroll_batch(agent_params, valid_batch["observations"], num_actions, hidden)
  logits = out["logits"]
  logp = jax.nn.log_softmax(logits, axis=-1)
  if "optimal_actions" in valid_batch:
    optimal = jnp.take_along_axis(logp, valid_batch["optimal_actions"][..., None], axis=-1)[..., 0]
    return -jnp.mean(optimal)
  chosen = jnp.take_along_axis(logp, valid_batch["actions"][..., None], axis=-1)[..., 0]
  rets = discounted_returns(valid_batch["rewards"], valid_batch["terminal"], gamma)
  adv = rets - jnp.mean(rets)
  adv = adv / (jnp.std(adv) + 1e-6)
  pg = -jnp.mean(chosen * jax.lax.stop_gradient(adv))
  entropy = -jnp.mean(jnp.sum(jax.nn.softmax(logits) * logp, axis=-1))
  # Entropy is a tiny validation regularizer only; the inner update rule itself
  # is free to discover stronger or weaker entropy-seeking behaviour.
  return pg - 1e-3 * entropy


def scan_inner_updates(agent_params, rule_params, rule_memory, train_batches,
                       num_actions: int, hidden: int, inner_lr: float):
  def step(carry, batch):
    p, memory = carry
    p, memory = inner_update(p, rule_params, memory, batch, num_actions, hidden, inner_lr)
    return (p, memory), None

  (agent_params, rule_memory), _ = jax.lax.scan(
      step, (agent_params, rule_memory), train_batches)
  return agent_params, rule_memory


def meta_objective(rule_params, initial_agent_params, rule_memory, train_batches,
                   valid_batch, num_actions: int, hidden: int, inner_lr: float):
  agent_params = initial_agent_params
  memory = rule_memory
  agent_params, memory = scan_inner_updates(
      agent_params, rule_params, memory, train_batches, num_actions, hidden, inner_lr)
  return validation_loss(agent_params, valid_batch, num_actions, hidden)


def meta_step(rule_params, opt_state, initial_agent_params, rule_memory, train_batches,
              valid_batch, num_actions: int, hidden: int, inner_lr: float, meta_lr: float):
  loss, grads = jax.value_and_grad(meta_objective)(
      rule_params, initial_agent_params, rule_memory, train_batches, valid_batch,
      num_actions, hidden, inner_lr)
  new_params, new_opt_state = Adam.update(rule_params, grads, opt_state, lr=meta_lr)
  return new_params, new_opt_state, loss


def onpolicy_validation_loss(agent_params, env_step_impl, env_state, obs, rng,
                             num_actions: int, hidden: int, rollout_len: int, gamma=0.99,
                             agent_state=None):
  """Score-function validation on trajectories actually generated by the updated policy.

  Environment dynamics and discrete action choices are treated as black boxes;
  the only differentiable term is the policy score.  This is the correct causal
  performance signal, unlike reweighting a fixed random batch.
  """
  def step(carry, step_rng):
    env_state_t, obs_t, h_t = carry
    out, new_h = compact_agent.forward(agent_params, h_t, obs_t, num_actions)
    act_rng, env_rng = jax.random.split(step_rng)
    action = jax.random.categorical(act_rng, out["logits"], axis=-1).astype(jnp.int32)
    new_env_state, next_obs, reward, terminal = env_step_impl(env_rng, env_state_t, action)
    return (new_env_state, next_obs, new_h), (out["logits"], action, reward, terminal)

  h0 = compact_agent.initial_state(obs.shape[0], hidden) if agent_state is None else agent_state
  _, (logits, actions, rewards, terminal) = jax.lax.scan(
      step, (env_state, obs, h0), jax.random.split(rng, rollout_len))
  logp = jax.nn.log_softmax(logits, axis=-1)
  chosen = jnp.take_along_axis(logp, actions[..., None], axis=-1)[..., 0]
  rets = discounted_returns(rewards, terminal, gamma)
  # Reward-to-go baseline; normalization makes the scale comparable across the
  # procedural environment suite without becoming part of the learned rule.
  adv = rets - jnp.mean(rets, axis=1, keepdims=True)
  adv = adv / (jnp.std(adv) + 1e-6)
  pg = -jnp.mean(chosen * jax.lax.stop_gradient(adv))
  return pg


def make_meta_step(env_step_impl, num_actions: int, hidden: int, rollout_len: int,
                   inner_lr: float, meta_lr: float, inner_steps: int = 2):
  """Build a meta-update using on-policy validation rollouts."""

  def objective(rule_params, initial_agent_params, rule_memory, train_batches, valid_init):
    agent_params = initial_agent_params
    memory = rule_memory
    for batch in train_batches[:inner_steps]:
      agent_params, memory = inner_update(
          agent_params, rule_params, memory, batch, num_actions, hidden, inner_lr)
    env_state, obs, rng = valid_init
    return onpolicy_validation_loss(
        agent_params, env_step_impl, env_state, obs, rng,
        num_actions, hidden, rollout_len)

  def meta_step(rule_params, opt_state, initial_agent_params, rule_memory,
                train_batches, valid_init):
    loss, grads = jax.value_and_grad(objective)(
        rule_params, initial_agent_params, rule_memory, train_batches, valid_init)
    new_params, new_opt_state = Adam.update(rule_params, grads, opt_state, lr=meta_lr)
    return new_params, new_opt_state, loss

  return meta_step
