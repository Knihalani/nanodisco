"""Self-supervised credit-representation bootstrap.

This stage deliberately does not install an update rule.  It trains the reverse
memory and factorized multiplicative readout to expose sufficient statistics of
future trajectory structure: rewards at several timescales, termination timing,
and action/future-reward interactions.  The output heads remain free; discovery
then starts from a substrate where credit information is linearly accessible
instead of hoping random features accidentally contain it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .meta_train import discounted_returns


def future_statistics(actions, rewards, terminal, num_actions: int):
  """Algorithm-agnostic future statistics for each timestep.

  Returns [T,B,D].  These are measurements of what happened, not instructions
  for what the discovered update ought to do with them.
  """
  onehot = jax.nn.one_hot(actions, num_actions, dtype=jnp.float32)
  pieces = []
  for gamma in (0.0, 0.5, 0.9, 0.99):
    ret = discounted_returns(rewards, terminal, gamma)[..., None]
    pieces.append(ret)
    pieces.append(onehot * ret)
  # Discounted termination proximity gives the memory a clock/horizon signal.
  termf = terminal.astype(jnp.float32)
  pieces.append(discounted_returns(termf, terminal, 0.9)[..., None])
  return jnp.concatenate(pieces, axis=-1)


def statistic_dim(num_actions: int) -> int:
  return 4 * (1 + num_actions) + 1


def init_probe(rng, input_dim: int, output_dim: int):
  from .core import init_dense
  return init_dense(rng, input_dim, output_dim, scale=0.1)


def probe_loss(rule_params, probe_params, memory, agent_out, actions, rewards, terminal):
  from .rule import apply_rule
  from .core import dense
  meta, _ = apply_rule(rule_params, memory, agent_out, actions, rewards, terminal)
  target = future_statistics(actions, rewards, terminal, actions.shape[-1] if len(actions.shape) > 2 else meta["pi"].shape[-1])
  pred = dense(meta["readout"], probe_params)
  return jnp.mean(jnp.square(pred - jax.lax.stop_gradient(target)))


def invariant_future_statistics(actions, rewards, terminal, agent_out=None):
  """Action-count-independent future statistics.

  Unlike the original diagnostic probe, this does not encode action identity.
  Action-credit multiplication is left to the permutation-equivariant per-action
  readout, which receives a taken-action indicator at scoring time.
  """
  pieces = []
  for gamma in (0.0, 0.5, 0.9, 0.99):
    pieces.append(discounted_returns(rewards, terminal, gamma)[..., None])
  termf = terminal.astype(jnp.float32)
  pieces.append(discounted_returns(termf, terminal, 0.9)[..., None])
  if agent_out is not None:
    logits = agent_out["logits"]
    probs = jax.nn.softmax(logits, axis=-1)
    entropy = -jnp.sum(probs * jax.nn.log_softmax(logits, axis=-1), axis=-1)
    pieces.append(entropy[..., None])
  return jnp.concatenate(pieces, axis=-1)


def invariant_statistic_dim(include_entropy: bool = True):
  return 5 + (1 if include_entropy else 0)


def invariant_probe_loss(rule_params, probe_params, memory, agent_out, actions, rewards, terminal, rule_impl):
  from .core import dense
  meta, _ = rule_impl.apply_rule(rule_params, memory, agent_out, actions, rewards, terminal)
  target = invariant_future_statistics(actions, rewards, terminal, agent_out)
  pred = dense(meta["readout"], probe_params)
  return jnp.mean(jnp.square(pred - jax.lax.stop_gradient(target)))


def invariant_probe_loss_with_memory(rule_params, probe_params, memory_probe_params, memory,
                                     agent_out, actions, rewards, terminal, rule_impl):
  """Bootstrap both instantaneous credit readout and cross-rollout memory.

  The memory probe only asks the memory to retain measurements of the rollout
  that produced it.  It does not prescribe how the discovered update should use
  those measurements.
  """
  from .core import dense
  meta, new_memory = rule_impl.apply_rule(rule_params, memory, agent_out, actions, rewards, terminal)
  target = invariant_future_statistics(actions, rewards, terminal, agent_out)
  pred = dense(meta["readout"], probe_params)
  timestep_loss = jnp.mean(jnp.square(pred - jax.lax.stop_gradient(target)))
  summary = jnp.mean(target, axis=0)
  memvec = new_memory["vec"] if isinstance(new_memory, dict) else new_memory
  mem_pred = dense(memvec, memory_probe_params)
  memory_loss = jnp.mean(jnp.square(mem_pred - jax.lax.stop_gradient(summary)))
  return timestep_loss + memory_loss
