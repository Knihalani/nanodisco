"""Fused softmax retrieval (flash-attention style) as a Pallas Triton kernel.

The episodic rule's memory read is softmax(q.k^T + logmass) @ V over M slots.  XLA
lowers it to a similarity GEMM that writes a (B,Q,M) score tensor to HBM, a
max/exp/sum fusion that reads it back (and writes the exponentials), and a readout
GEMM that reads them again.  On a T4 at the discovery shape those passes over the
score tensor are ~60% of device time (log §47: sgemm 64x64_nn + 128x32_tn +
exponential-reduce fusion) and are bandwidth bound.  This kernel keeps the scores
on chip: one program per memory instance b streams the slot table in blocks of
BLOCK_M rows with an online (running-max) softmax, so HBM traffic is just
q, keys, logmass, values and the outputs.

Value semantics match the unfused read up to float rounding (the online softmax
rescales partial sums; with half inputs the exponentials are rounded after the
running-max shift instead of the global-max shift).  Forward only.

GPU only (Pallas Triton).  `interpret=True` runs the same kernel on any backend
for correctness tests.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

try:  # Pallas is optional: the caller falls back to the XLA path when it is absent.
  from jax.experimental import pallas as pl
  from jax.experimental.pallas import triton as plgpu
except Exception:  # pragma: no cover
  pl = None
  plgpu = None


def _next_pow2(n):
  p = 1
  while p < n:
    p *= 2
  return p


def _kernel(q_ref, k_ref, lm_ref, *refs, n_vals, block_m, n_blocks, half):
  v_refs = refs[:n_vals]
  o_refs = refs[n_vals:2 * n_vals]
  iz_ref = refs[2 * n_vals]
  q = q_ref[...]
  if half is not None:
    q = q.astype(half)
  qp = q.shape[0]

  def body(i, carry):
    m_i, l_i, accs = carry
    sl = pl.ds(i * block_m, block_m)
    k = k_ref[sl, :]
    if half is not None:
      k = k.astype(half)
    else:
      k = k.astype(jnp.float32)
    s = plgpu.dot(q, k, trans_b=True, allow_tf32=False) + lm_ref[sl][None, :]  # (QP, BM) fp32
    m_new = jnp.maximum(m_i, jnp.max(s, axis=1))
    alpha = jnp.exp(m_i - m_new)
    p = jnp.exp(s - m_new[:, None])
    l_new = l_i * alpha + jnp.sum(p, axis=1)
    pd = p.astype(half) if half is not None else p
    new_accs = []
    for v_ref, acc in zip(v_refs, accs):
      v = v_ref[sl, :]
      v = v.astype(half) if half is not None else v.astype(jnp.float32)
      new_accs.append(acc * alpha[:, None] + plgpu.dot(pd, v, allow_tf32=False))
    return m_new, l_new, tuple(new_accs)

  m0 = jnp.full((qp,), -jnp.inf, jnp.float32)
  l0 = jnp.zeros((qp,), jnp.float32)
  a0 = tuple(jnp.zeros((qp, r.shape[-1]), jnp.float32) for r in o_refs)
  _, l_f, accs = jax.lax.fori_loop(0, n_blocks, body, (m0, l0, a0))
  inv = 1.0 / l_f
  for o_ref, acc in zip(o_refs, accs):
    o_ref[...] = acc * inv[:, None]
  iz_ref[...] = inv


def supported(q_dim, m, block_m=128):
  return pl is not None and m % min(block_m, m) == 0


@functools.partial(jax.jit, static_argnames=("half", "block_m", "num_warps", "num_stages", "interpret"))
def fused_softmax_read(q, keys, logmass, vals, half=None, block_m=128, num_warps=4,
                       num_stages=2, interpret=False):
  """softmax(q @ keys^T + logmass) @ V for each V in `vals`, and 1/Z.

  q: (B,Q,K) (temperature already folded in); keys: (B,M,K); logmass: (B,M);
  vals: tuple of (B,M,V_i).  half: None (fp32 dots) or a half dtype name
  ("fp16"/"bf16"): q, keys, the exponentials and V enter the dots in that format
  with fp32 accumulation (tensor-core MMA semantics).  Returns ([(B,Q,V_i)], (B,Q,1)).
  """
  hdt = {None: None, "fp16": jnp.float16, "bf16": jnp.bfloat16}[half]
  b, nq, kd = q.shape
  m = keys.shape[1]
  bm = min(block_m, m)
  assert m % bm == 0, (m, bm)
  qp = max(16, _next_pow2(nq))
  kp = max(16, _next_pow2(kd))
  if qp != nq or kp != kd:
    q = jnp.pad(q, ((0, 0), (0, qp - nq), (0, kp - kd)))
  if kp != kd:
    keys = jnp.pad(keys, ((0, 0), (0, 0), (0, kp - kd)))
  vals = tuple(vals)
  vws = [v.shape[-1] for v in vals]
  vps = [max(16, _next_pow2(w)) for w in vws]
  vals = tuple(jnp.pad(v, ((0, 0), (0, 0), (0, vp - w))) if vp != w else v
               for v, w, vp in zip(vals, vws, vps))
  logmass = logmass.astype(jnp.float32)
  kernel = functools.partial(_kernel, n_vals=len(vals), block_m=bm, n_blocks=m // bm, half=hdt)
  in_specs = ([pl.BlockSpec((None, qp, kp), lambda i: (i, 0, 0)),
               pl.BlockSpec((None, m, kp), lambda i: (i, 0, 0)),
               pl.BlockSpec((None, m), lambda i: (i, 0))]
              + [pl.BlockSpec((None, m, vp), lambda i: (i, 0, 0)) for vp in vps])
  out_specs = ([pl.BlockSpec((None, qp, vp), lambda i: (i, 0, 0)) for vp in vps]
               + [pl.BlockSpec((None, qp), lambda i: (i, 0))])
  out_shape = ([jax.ShapeDtypeStruct((b, qp, vp), jnp.float32) for vp in vps]
               + [jax.ShapeDtypeStruct((b, qp), jnp.float32)])
  kw = {}
  if not interpret:
    kw["compiler_params"] = plgpu.CompilerParams(num_warps=num_warps, num_stages=num_stages)
  outs = pl.pallas_call(kernel, grid=(b,), in_specs=in_specs, out_specs=out_specs,
                        out_shape=out_shape, interpret=interpret, **kw)(q, keys, logmass, *vals)
  res = [o[:, :nq, :w] for o, w in zip(outs[:-1], vws)]
  return res, outs[-1][:, :nq, None]


def reference_softmax_read(q, keys, logmass, vals, half=None):
  """The unfused XLA read (same math as rule_episodic._softmax_read with temp folded)."""
  hdt = {None: None, "fp16": jnp.float16, "bf16": jnp.bfloat16}[half]
  if hdt is None:
    sim = jnp.einsum("bqk,bmk->bqm", q, keys.astype(jnp.float32))
  else:
    sim = jnp.einsum("bqk,bmk->bqm", q.astype(hdt), keys.astype(hdt), preferred_element_type=jnp.float32)
  scores = sim + logmass[:, None, :]
  smax = jnp.max(scores, axis=-1, keepdims=True)
  e = jnp.exp(scores - smax)
  z = jnp.sum(e, axis=-1, keepdims=True)
  outs = []
  for v in vals:
    if hdt is None:
      outs.append(jnp.einsum("bqm,bmv->bqv", e, v.astype(jnp.float32)) / z)
    else:
      outs.append(jnp.einsum("bqm,bmv->bqv", e.astype(hdt), v.astype(hdt), preferred_element_type=jnp.float32) / z)
  return outs, 1.0 / z
