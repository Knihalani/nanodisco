"""Action-invariant compact learned update rule.

Version 2 removes every fixed-width action vector from the rule substrate.  The
memory sees only permutation-invariant aggregates, and policy targets are scored
by a shared per-action readout.  Consequently one rule can be meta-trained and
deployed across environments with different discrete action counts without
changing its parameter shapes.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .core import init_dense, dense, categorical_kl, sign_log


def init_params(rng, feature_dim: int, latent: int = 16,
                hidden: int = 64, memory: int = 24, rank: int = 16):
  keys = jax.random.split(rng, 13)
  gate = init_dense(keys[1], hidden, hidden)
  gate = gate | {"b": jnp.linspace(-2.0, 4.0, hidden, dtype=jnp.float32)}
  return {
      "in": init_dense(keys[0], feature_dim, hidden),
      "gate": gate,
      "write": init_dense(keys[2], hidden, hidden),
      "mem_mod": init_dense(keys[3], memory, hidden),
      "mem_in": init_dense(keys[4], hidden, memory),
      "mem_rec": init_dense(keys[5], memory, memory),
      "mix_u": init_dense(keys[6], hidden, rank),
      "mix_v": init_dense(keys[7], hidden, rank),
      # Shared permutation-equivariant action scorer.  Inputs are the timestep
      # readout plus action-local statistics; no action index or fixed-width
      # action embedding is used.
      "pi_in": init_dense(keys[8], 3 * rank + latent + 3, rank),
      "pi_out": init_dense(keys[9], rank, 1, scale=0.1),
      "y": init_dense(keys[10], rank, latent, scale=0.1),
      "z": init_dense(keys[11], rank, latent, scale=0.1),
      "pi_gain": init_dense(keys[12], rank, 1, scale=0.1),
      # Learned global multiplier for the otherwise fixed inner optimizer step.
      # Zero initially means exactly the caller's reference learning rate.
      "lr_scale": jnp.zeros((), dtype=jnp.float32),
  }


def initial_memory(memory: int = 24, batch_size: int | None = None):
  shape = (memory,) if batch_size is None else (batch_size, memory)
  return jnp.zeros(shape, dtype=jnp.float32)


def batch_lookup(x, actions):
  return jnp.take_along_axis(x, actions[..., None, None], axis=-2)[..., 0, :]


def reverse_linear_memory(x, params):
  a = jax.nn.sigmoid(dense(x, params["gate"]))
  b = dense(x, params["write"])

  def step(h_next, inp):
    a_t, b_t = inp
    h = a_t * h_next + b_t
    return h, h

  zero = jnp.zeros_like(b[0])
  _, hs = jax.lax.scan(step, zero, (a, b), reverse=True, unroll=True)
  return hs


def build_features(agent_out, actions, rewards, terminal):
  logits = agent_out["logits"]
  probs = jax.nn.softmax(logits, axis=-1)
  logp = jax.nn.log_softmax(logits, axis=-1)
  z_taken = batch_lookup(agent_out["z"], actions)
  z_mean = jnp.sum(probs[..., None] * agent_out["z"], axis=-2)
  entropy = -jnp.sum(probs * logp, axis=-1)
  logp_taken = jnp.take_along_axis(logp, actions[..., None], axis=-1)[..., 0]
  prob_taken = jnp.take_along_axis(probs, actions[..., None], axis=-1)[..., 0]
  max_prob = jnp.max(probs, axis=-1)
  top2, _ = jax.lax.top_k(probs, 2)
  margin = top2[..., 0] - top2[..., 1]
  num_actions = logits.shape[-1]
  action_scale = jnp.log(jnp.asarray(num_actions, dtype=jnp.float32)) * jnp.ones_like(entropy)

  return jnp.concatenate([
      sign_log(rewards)[..., None],
      terminal[..., None].astype(jnp.float32),
      entropy[..., None],
      logp_taken[..., None],
      prob_taken[..., None],
      max_prob[..., None],
      margin[..., None],
      action_scale[..., None],
      z_taken,
      z_mean,
  ], axis=-1)


def feature_dim(latent: int) -> int:
  return 8 + 2 * latent


def inner_lr_multiplier(params):
  return jnp.exp(jnp.clip(params.get("lr_scale", jnp.zeros((), dtype=jnp.float32)), -3.0, 3.0))


def apply_rule(params, memory, agent_out, actions, rewards, terminal):
  features = build_features(agent_out, actions, rewards, terminal)
  x = jax.nn.relu(dense(features, params["in"]))
  h = reverse_linear_memory(x, params)
  if memory.ndim == 1:
    modulation = jnp.tanh(dense(memory, params["mem_mod"]))
    h = h * (1.0 + modulation[None, None, :])
  else:
    # Independent environment lanes need independent credit/value adaptation
    # state.  A single shared memory would average unrelated MDPs together.
    modulation = jnp.tanh(dense(memory, params["mem_mod"]))
    h = h * (1.0 + modulation[None, :, :])
  r = jnp.tanh(dense(h, params["mix_u"])) * jax.nn.sigmoid(dense(h, params["mix_v"]))

  logits = agent_out["logits"]
  probs = jax.nn.softmax(logits, axis=-1)
  centered = logits - jnp.mean(logits, axis=-1, keepdims=True)
  scaled = centered / (jnp.std(centered, axis=-1, keepdims=True) + 1e-5)
  taken = jax.nn.one_hot(actions, logits.shape[-1], dtype=jnp.float32)
  rb = jnp.repeat(r[..., None, :], logits.shape[-1], axis=-2)
  action_feat = jnp.concatenate([
      probs[..., None],
      scaled[..., None],
      taken[..., None],
      agent_out["z"],
  ], axis=-1)
  # Preserve the multiplicative credit primitives instead of forcing a shallow
  # ReLU network to synthesize them.  The sign, magnitude, timescale, and use of
  # every term remain learned; this is factorization, not a fixed update rule.
  credit_feat = jnp.concatenate([
      taken[..., None] * rb,
      (1.0 - taken[..., None]) * rb,
  ], axis=-1)
  pi_h = jax.nn.relu(dense(jnp.concatenate([rb, credit_feat, action_feat], axis=-1), params["pi_in"]))
  pi_raw = dense(pi_h, params["pi_out"])[..., 0]
  pi_raw = pi_raw - jnp.mean(pi_raw, axis=-1, keepdims=True)
  # Softmax targets have a meaningful inverse temperature but an uninteresting
  # radial parameterization: small random directions sit on a flat plateau while
  # large directions saturate into piecewise-constant one-hot targets.  Split
  # direction and gain so discovery can rotate the target distribution without
  # first having to amplify or decompress it.
  direction = pi_raw / (jnp.sqrt(jnp.mean(jnp.square(pi_raw), axis=-1, keepdims=True)) + 1e-3)
  gain = jax.nn.softplus(dense(r, params["pi_gain"]))[..., 0]
  pi = gain[..., None] * direction

  y = dense(r, params["y"])
  z = dense(r, params["z"])
  y = y - jnp.mean(y, axis=-1, keepdims=True)
  z = z - jnp.mean(z, axis=-1, keepdims=True)
  out = {"pi": pi, "y": y, "z": z, "readout": r, "features": features}

  if memory.ndim == 1:
    mem_in = jnp.mean(x, axis=(0, 1))
  else:
    mem_in = jnp.mean(x, axis=0)
  new_memory = jnp.tanh(dense(mem_in, params["mem_in"]) + dense(memory, params["mem_rec"]))
  return out, new_memory


def agent_loss(agent_out, actions, rewards, meta_out,
               pi_cost=1.0, y_cost=1.0, z_cost=1.0, backprop: bool = False):
  logits = agent_out["logits"]
  y = agent_out["y"]
  z_taken = batch_lookup(agent_out["z"], actions)
  if backprop:
    pi_target, y_target, z_target = meta_out["pi"], meta_out["y"], meta_out["z"]
  else:
    pi_target = jax.lax.stop_gradient(meta_out["pi"])
    y_target = jax.lax.stop_gradient(meta_out["y"])
    z_target = jax.lax.stop_gradient(meta_out["z"])
  pi_loss = categorical_kl(pi_target, logits)
  y_loss = categorical_kl(y_target, y)
  z_loss = categorical_kl(z_target, z_taken)
  total = pi_cost * pi_loss + y_cost * y_loss + z_cost * z_loss
  loss = jnp.mean(total)
  probs = jax.nn.softmax(logits, axis=-1)
  entropy = -jnp.sum(probs * jax.nn.log_softmax(logits, axis=-1), axis=-1)
  return loss, {
      "loss": loss,
      "pi_loss": jnp.mean(pi_loss),
      "y_loss": jnp.mean(y_loss),
      "z_loss": jnp.mean(z_loss),
      "entropy": jnp.mean(entropy),
  }
