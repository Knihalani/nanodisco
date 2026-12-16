"""Triton (via jax-triton) backend of the fused retrieval kernels, for pre-Ampere GPUs.

XLA's Pallas-Triton path refuses compute capability < 8.0 ("Triton support is only
enabled for Ampere GPUs"), which rules out the T4 (sm75).  The same kernels written
in the Triton DSL and compiled by the `triton` package itself run there: jax-triton
compiles them to PTX and launches them through jaxlib's `triton_kernel_call` custom
call, which does not go through XLA's Triton emitter.  Requires `pip install triton
jax-triton` (GPU only).  Semantics are those of nanodisco/fused_retrieval.py (the
Pallas versions, which are the CPU-testable reference via interpret mode).

All operands are padded by the caller to power-of-two widths >= 16, so the kernels
need no masks: q (B,QP,KP), keys (B,M,KP), vals (B,M,VP), M % BM == 0.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

try:
  import triton
  import triton.language as tl
  import jax_triton as jt
except Exception:  # pragma: no cover - optional dependency
  triton = None
  tl = None
  jt = None


def available():
  return jt is not None


if triton is not None:

  @triton.jit
  def _single_kernel(q_ptr, k_ptr, v_ptr, lm_ptr, o_ptr, iz_ptr,
                     QP: tl.constexpr, KP: tl.constexpr, VP: tl.constexpr, M: tl.constexpr,
                     BM: tl.constexpr, HALF: tl.constexpr):
    b = tl.program_id(0)
    rq = tl.arange(0, QP)
    rk = tl.arange(0, KP)
    rv = tl.arange(0, VP)
    q = tl.load(q_ptr + b * QP * KP + rq[:, None] * KP + rk[None, :])
    if HALF:
      q = q.to(tl.float16)
    else:
      q = q.to(tl.float32)
    m_i = tl.full((QP,), float("-inf"), tl.float32)
    l_i = tl.zeros((QP,), tl.float32)
    acc = tl.zeros((QP, VP), tl.float32)
    for start in range(0, M, BM):
      rm = start + tl.arange(0, BM)
      k = tl.load(k_ptr + b * M * KP + rm[:, None] * KP + rk[None, :])
      v = tl.load(v_ptr + b * M * VP + rm[:, None] * VP + rv[None, :])
      lm = tl.load(lm_ptr + b * M + rm)
      if HALF:
        k = k.to(tl.float16)
        v = v.to(tl.float16)
        s = tl.dot(q, tl.trans(k))
      else:
        k = k.to(tl.float32)
        v = v.to(tl.float32)
        s = tl.dot(q, tl.trans(k), input_precision="ieee")
      s = s + lm[None, :]
      m_new = tl.maximum(m_i, tl.max(s, axis=1))
      alpha = tl.exp(m_i - m_new)
      p = tl.exp(s - m_new[:, None])
      l_i = l_i * alpha + tl.sum(p, axis=1)
      if HALF:
        pv = tl.dot(p.to(tl.float16), v)
      else:
        pv = tl.dot(p, v, input_precision="ieee")
      acc = acc * alpha[:, None] + pv
      m_i = m_new
    inv = 1.0 / l_i
    tl.store(o_ptr + b * QP * VP + rq[:, None] * VP + rv[None, :], acc * inv[:, None])
    tl.store(iz_ptr + b * QP + rq, inv)

  @triton.jit
  def _dual_kernel(q_ptr, k_ptr, v_ptr, lmo_ptr, lmn_ptr, live_ptr,
                   oo_ptr, izo_ptr, mn_ptr, ln_ptr, an_ptr, mx_ptr,
                   QP: tl.constexpr, KP: tl.constexpr, VP: tl.constexpr, M: tl.constexpr,
                   BM: tl.constexpr, HALF: tl.constexpr, MAXSIM: tl.constexpr):
    b = tl.program_id(0)
    rq = tl.arange(0, QP)
    rk = tl.arange(0, KP)
    rv = tl.arange(0, VP)
    q = tl.load(q_ptr + b * QP * KP + rq[:, None] * KP + rk[None, :])
    if HALF:
      q = q.to(tl.float16)
    else:
      q = q.to(tl.float32)
    mo = tl.full((QP,), float("-inf"), tl.float32)
    lo = tl.zeros((QP,), tl.float32)
    ao = tl.zeros((QP, VP), tl.float32)
    mn = tl.full((QP,), float("-inf"), tl.float32)
    ln = tl.zeros((QP,), tl.float32)
    an = tl.zeros((QP, VP), tl.float32)
    mx = tl.full((QP,), float("-inf"), tl.float32)
    for start in range(0, M, BM):
      rm = start + tl.arange(0, BM)
      k = tl.load(k_ptr + b * M * KP + rm[:, None] * KP + rk[None, :])
      v = tl.load(v_ptr + b * M * VP + rm[:, None] * VP + rv[None, :])
      lmo = tl.load(lmo_ptr + b * M + rm)
      lmn = tl.load(lmn_ptr + b * M + rm)
      if HALF:
        k = k.to(tl.float16)
        v = v.to(tl.float16)
        sim = tl.dot(q, tl.trans(k))
      else:
        k = k.to(tl.float32)
        v = v.to(tl.float32)
        sim = tl.dot(q, tl.trans(k), input_precision="ieee")
      # pre-write read
      s = sim + lmo[None, :]
      m_new = tl.maximum(mo, tl.max(s, axis=1))
      alpha = tl.exp(mo - m_new)
      p = tl.exp(s - m_new[:, None])
      lo = lo * alpha + tl.sum(p, axis=1)
      if HALF:
        pv = tl.dot(p.to(tl.float16), v)
      else:
        pv = tl.dot(p, v, input_precision="ieee")
      ao = ao * alpha[:, None] + pv
      mo = m_new
      # post-write state over the unwritten slots
      s = sim + lmn[None, :]
      m_new = tl.maximum(mn, tl.max(s, axis=1))
      alpha = tl.exp(mn - m_new)
      p = tl.exp(s - m_new[:, None])
      ln = ln * alpha + tl.sum(p, axis=1)
      if HALF:
        pv = tl.dot(p.to(tl.float16), v)
      else:
        pv = tl.dot(p, v, input_precision="ieee")
      an = an * alpha[:, None] + pv
      mn = m_new
      if MAXSIM:
        live = tl.load(live_ptr + b * M + rm)
        mx = tl.maximum(mx, tl.max(tl.where(live[None, :] > 0, sim, float("-inf")), axis=1))
    inv = 1.0 / lo
    tl.store(oo_ptr + b * QP * VP + rq[:, None] * VP + rv[None, :], ao * inv[:, None])
    tl.store(izo_ptr + b * QP + rq, inv)
    tl.store(mn_ptr + b * QP + rq, mn)
    tl.store(ln_ptr + b * QP + rq, ln)
    tl.store(an_ptr + b * QP * VP + rq[:, None] * VP + rv[None, :], an)
    tl.store(mx_ptr + b * QP + rq, mx)


def _flat_vmap(fn):
  """vmap rule for a per-instance kernel call: fold the vmapped axis into the leading
  instance axis B (jax-triton's primitive has no batching rule)."""
  f = jax.custom_batching.custom_vmap(fn)

  @f.def_vmap
  def _rule(axis_size, in_batched, *args):
    args = [a if bt else jnp.broadcast_to(a, (axis_size,) + a.shape) for a, bt in zip(args, in_batched)]
    flat = [a.reshape((-1,) + a.shape[2:]) for a in args]
    outs = f(*flat)
    outs = [o.reshape((axis_size, -1) + o.shape[1:]) for o in outs]
    return outs, [True] * len(outs)

  return f


def _out_kw():
  """jax-triton renamed triton_call's out_shape to out_type (0.5)."""
  if jt is None:
    return "out_type"
  import inspect
  try:
    return "out_type" if "out_type" in inspect.signature(jt.triton_call).parameters else "out_shape"
  except (TypeError, ValueError):
    return "out_type"


_OUT_KW = _out_kw()


@functools.lru_cache(maxsize=None)
def _single_call(half, block_m, num_warps, num_stages):
  def call(q, keys, vals, logmass):
    b, qp, kp = q.shape
    m, vp = keys.shape[1], vals.shape[-1]
    return list(jt.triton_call(
        q, keys, vals, logmass, kernel=_single_kernel,
        **{_OUT_KW: [jax.ShapeDtypeStruct((b, qp, vp), jnp.float32), jax.ShapeDtypeStruct((b, qp), jnp.float32)]},
        grid=(b,), num_warps=num_warps, num_stages=num_stages,
        QP=qp, KP=kp, VP=vp, M=m, BM=block_m, HALF=half is not None))
  return _flat_vmap(call)


@functools.lru_cache(maxsize=None)
def _dual_call(half, block_m, num_warps, num_stages, maxsim):
  def call(q, keys, vals, lm_old, lm_new, live_arr):
    b, qp, kp = q.shape
    m, vp = keys.shape[1], vals.shape[-1]
    f32 = jnp.float32
    return list(jt.triton_call(
        q, keys, vals, lm_old, lm_new, live_arr, kernel=_dual_kernel,
        **{_OUT_KW: [jax.ShapeDtypeStruct((b, qp, vp), f32), jax.ShapeDtypeStruct((b, qp), f32),
                   jax.ShapeDtypeStruct((b, qp), f32), jax.ShapeDtypeStruct((b, qp), f32),
                   jax.ShapeDtypeStruct((b, qp, vp), f32), jax.ShapeDtypeStruct((b, qp), f32)]},
        grid=(b,), num_warps=num_warps, num_stages=num_stages,
        QP=qp, KP=kp, VP=vp, M=m, BM=block_m, HALF=half is not None, MAXSIM=maxsim))
  return _flat_vmap(call)


def single(q, keys, vals, logmass, half, block_m, num_warps, num_stages):
  """Padded operands -> (out (B,QP,VP), inv_z (B,QP))."""
  return tuple(_single_call(half, block_m, num_warps, num_stages)(q, keys, vals, logmass))


def dual(q, keys, vals, lm_old, lm_new, live, half, block_m, num_warps, num_stages):
  """Padded operands -> (oo, izo, mn, ln, an, mx); live None disables mx (returned as -inf)."""
  maxsim = live is not None
  live_arr = live.astype(jnp.float32) if maxsim else lm_old  # placeholder pointer when unused
  return tuple(_dual_call(half, block_m, num_warps, num_stages, maxsim)(q, keys, vals, lm_old, lm_new, live_arr))
