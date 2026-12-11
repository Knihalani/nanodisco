"""Compact learned update rule.

Unlike DiscoRL's released implementation, the rule does not need 600-dimensional
categorical prediction artifacts, a per-action recurrent transition model, a
separate target-network pass, or a hard-coded value-loss scaffold.  It observes
only policy/latent predictions plus reward and termination streams and directly
produces targets for those predictions.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .core import init_dense, dense, categorical_kl, sign_log


def init_params(rng, feature_dim: int, num_actions: int, latent: int = 16,
                hidden: int = 64, memory: int = 24, rank: int = 16):
  keys = jax.random.split(rng, 10)
  gate = init_dense(keys[1], hidden, hidden)
  # Initialize the affine memory across a spectrum of timescales.  Random
  # zero-biased gates have a half-life of barely one step, which makes reward
  # propagation needlessly hard to discover; the rule remains free to use,
  # modulate, or ignore every channel.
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
      "pi": init_dense(keys[8], rank, num_actions, scale=0.02),
      "y": init_dense(keys[9], rank, latent, scale=0.02),
      "z": init_dense(keys[0], rank, latent, scale=0.02),
  }


def initial_memory(memory: int = 24):
  return jnp.zeros((memory,), dtype=jnp.float32)


def batch_lookup(x, actions):
  return jnp.take_along_axis(x, actions[..., None, None], axis=-2)[..., 0, :]


def reverse_linear_memory(x, params):
  """Input-conditioned affine memory, evaluated backwards over time.

  h_t = a_t * h_{t+1} + b_t.  There is deliberately no dense hidden-hidden
  matrix.  The recurrence can represent bootstrapping and credit assignment,
  but costs a tiny fraction of an LSTM and admits parallel affine-scan lowering.
  """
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

  return jnp.concatenate([
      sign_log(rewards)[..., None],
      terminal[..., None].astype(jnp.float32),
      entropy[..., None],
      logp_taken[..., None],
      probs,
      jax.nn.one_hot(actions, logits.shape[-1], dtype=jnp.float32),
      agent_out["y"],
      z_taken,
      z_mean,
  ], axis=-1)


def feature_dim(num_actions: int, latent: int) -> int:
  return 4 + 2 * num_actions + 3 * latent


def apply_rule(params, memory, agent_out, actions, rewards, terminal):
  """Produce targets for policy and compact predictions.

  Arrays are [T,B,...].  No target network pass is required.  Stop-gradient
  semantics are applied at the loss boundary, so the rule can use current
  predictions as bootstrapping/context signals without extra model evaluations.
  """
  features = build_features(agent_out, actions, rewards, terminal)
  x = jax.nn.relu(dense(features, params["in"]))
  h = reverse_linear_memory(x, params)

  modulation = jnp.tanh(dense(memory, params["mem_mod"]))
  h = h * (1.0 + modulation[None, None, :])

  # Factorized multiplicative readout.  Credit assignment is intrinsically
  # multiplicative (which action was taken x what happened later); a purely
  # linear readout over an affine memory cannot represent even that primitive.
  # The factors are learned and shared by every head, so this is architecture,
  # not a hard-coded update rule.
  r = jnp.tanh(dense(h, params["mix_u"])) * jax.nn.sigmoid(dense(h, params["mix_v"]))
  pi = dense(r, params["pi"])
  y = dense(r, params["y"])
  z = dense(r, params["z"])
  # Categorical targets are invariant to additive constants.  Canonicalizing
  # them removes useless flat directions from the discovery parameterization.
  pi = pi - jnp.mean(pi, axis=-1, keepdims=True)
  y = y - jnp.mean(y, axis=-1, keepdims=True)
  z = z - jnp.mean(z, axis=-1, keepdims=True)
  out = {
      "pi": pi,
      "y": y,
      "z": z,
      "readout": r,
      "features": features,
  }

  mem_in = jnp.mean(x, axis=(0, 1))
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
  mask = jnp.ones_like(rewards)
  loss = jnp.sum(total * mask) / (jnp.sum(mask) + 1e-8)
  probs = jax.nn.softmax(logits, axis=-1)
  entropy = -jnp.sum(probs * jax.nn.log_softmax(logits, axis=-1), axis=-1)
  logs = {
      "loss": loss,
      "pi_loss": jnp.mean(pi_loss),
      "y_loss": jnp.mean(y_loss),
      "z_loss": jnp.mean(z_loss),
      "entropy": jnp.mean(entropy),
  }
  return loss, logs
