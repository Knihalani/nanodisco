"""Small functional building blocks used by NanoDisco.

The hot path intentionally avoids object-oriented NN frameworks.  Parameters are
plain pytrees and every layer is a few dense operations, which keeps XLA's input
small and makes fusion/scan behaviour predictable.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def init_dense(rng, in_dim: int, out_dim: int, scale: float | None = None):
  if scale is None:
    scale = (2.0 / max(1, in_dim)) ** 0.5
  w = jax.random.normal(rng, (in_dim, out_dim), dtype=jnp.float32) * scale
  return {"w": w, "b": jnp.zeros((out_dim,), dtype=jnp.float32)}


def dense(x, p, activation=None):
  y = jnp.einsum("...i,io->...o", x, p["w"]) + p["b"]
  return y if activation is None else activation(y)


def init_mlp(rng, sizes):
  keys = jax.random.split(rng, len(sizes) - 1)
  return [init_dense(keys[i], sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1)]


def apply_mlp(x, ps, final_activation=None):
  for p in ps[:-1]:
    x = dense(x, p, jax.nn.relu)
  if ps:
    x = dense(x, ps[-1], final_activation)
  return x


def categorical_kl(target_logits, logits):
  """KL(softmax(target_logits) || softmax(logits)), summed over categories."""
  target_logp = jax.nn.log_softmax(target_logits, axis=-1)
  logp = jax.nn.log_softmax(logits, axis=-1)
  target_p = jnp.exp(target_logp)
  return jnp.sum(target_p * (target_logp - logp), axis=-1)


def logsumexp(x, axis=-1):
  return jax.scipy.special.logsumexp(x, axis=axis)


def tree_zeros_like(tree):
  return jax.tree.map(jnp.zeros_like, tree)


def tree_add(a, b):
  return jax.tree.map(jnp.add, a, b)


def tree_scale(a, s):
  return jax.tree.map(lambda x: x * s, a)


class Adam:
  """Minimal Adam implementation with no dependency surface."""

  @staticmethod
  def init(params):
    return {
        "m": tree_zeros_like(params),
        "v": tree_zeros_like(params),
        "t": jnp.zeros((), dtype=jnp.int32),
    }

  @staticmethod
  def update(params, grads, state, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, max_norm=1.0,
             frozen=()):
    if frozen:
      # Leaves whose gradient is identically zero (frozen key features): with the
      # Adam.init invariant m == 0 their update is exactly p' = p, m' = 0, so skip.
      live = [k for k in params if k not in frozen]
      sub = lambda t: {k: t[k] for k in live}
      np_, ns = Adam.update(sub(params), sub(grads), {"m": sub(state["m"]), "v": sub(state["v"]), "t": state["t"]},
                            lr, beta1, beta2, eps, max_norm)
      return dict(params) | np_, {"m": dict(state["m"]) | ns["m"], "v": dict(state["v"]) | ns["v"], "t": ns["t"]}
    t = state["t"] + 1
    m = jax.tree.map(lambda m, g: beta1 * m + (1.0 - beta1) * g, state["m"], grads)
    v = jax.tree.map(lambda v, g: beta2 * v + (1.0 - beta2) * jnp.square(g), state["v"], grads)
    bc1 = 1.0 - beta1 ** t
    bc2 = 1.0 - beta2 ** t

    def upd(p, m_i, v_i):
      # Adam's second-moment denominator is a preconditioning statistic, not
      # part of the learned objective.  Stop-gradienting it is forward-identical
      # but avoids explosive/rational higher-order derivatives during meta-training.
      step = lr * (m_i / bc1) / (jnp.sqrt(jax.lax.stop_gradient(v_i) / bc2) + eps)
      return p - jnp.clip(step, -max_norm, max_norm)

    new_params = jax.tree.map(upd, params, m, v)
    return new_params, {"m": m, "v": v, "t": t}


def sign_log(x):
  return jnp.sign(x) * jnp.log1p(jnp.abs(x))
