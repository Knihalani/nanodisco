"""Small functional building blocks used by NanoDisco.

The hot path intentionally avoids object-oriented NN frameworks.  Parameters are
plain pytrees and every layer is a few dense operations, which keeps XLA's input
small and makes fusion/scan behaviour predictable.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp

# ND_DENSE_SPLIT=1 (opt-in, every dense layer in the process; the T4 A/B knob): fp32 dense
# layers as three fp16 tensor-core products with fp32 accumulation.  Each fp32 operand is
# scaled by a power of two to max|.| <= 1 (exact), split into hi = fp16(a) and lo = fp16(a - hi),
# and a @ b = hi@hi + (hi@lo + lo@hi) (the lo@lo term is below fp32 resolution).  About 21
# mantissa bits per operand: float-rounding-level error (test: bench/test_dense_split.py).
# Gradients use the same split products (custom VJP), so cotangents never round to fp16.
DENSE_SPLIT = os.environ.get("ND_DENSE_SPLIT", "0") == "1"


def _pow2_scale(a):
  m = jnp.max(jnp.abs(a))
  e = jnp.ceil(jnp.log2(jnp.maximum(m, jnp.float32(1e-30))))
  return jnp.exp2(e).astype(jnp.float32)


def _split16(a):
  s = jax.lax.stop_gradient(_pow2_scale(a))
  an = a / s
  hi = an.astype(jnp.float16)
  lo = (an - hi.astype(jnp.float32)).astype(jnp.float16)
  return hi, lo, s


def _mm3(eq, a, b):
  ah, al, sa = _split16(a)
  bh, bl, sb = _split16(b)
  f = lambda x, y: jnp.einsum(eq, x, y, preferred_element_type=jnp.float32)
  return (f(ah, bh) + (f(ah, bl) + f(al, bh))) * (sa * sb)


@jax.custom_vjp
def split_matmul(x, w):
  """x (..., i) @ w (i, o) in split fp16 (see DENSE_SPLIT)."""
  return _mm3("...i,io->...o", x, w)


def _split_matmul_fwd(x, w):
  return _mm3("...i,io->...o", x, w), (x, w)


def _split_matmul_bwd(res, g):
  x, w = res
  dx = _mm3("...o,io->...i", g, w)
  xf = x.reshape(-1, x.shape[-1])
  gf = g.reshape(-1, g.shape[-1])
  dw = _mm3("ni,no->io", xf, gf)
  return dx, dw


split_matmul.defvjp(_split_matmul_fwd, _split_matmul_bwd)


def init_dense(rng, in_dim: int, out_dim: int, scale: float | None = None):
  if scale is None:
    scale = (2.0 / max(1, in_dim)) ** 0.5
  w = jax.random.normal(rng, (in_dim, out_dim), dtype=jnp.float32) * scale
  return {"w": w, "b": jnp.zeros((out_dim,), dtype=jnp.float32)}


def dense(x, p, activation=None):
  if DENSE_SPLIT and x.dtype == jnp.float32 and p["w"].dtype == jnp.float32:
    y = split_matmul(x, p["w"]) + p["b"]
  else:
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
