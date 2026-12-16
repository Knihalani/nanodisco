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


import os as _os


def _use_triton(interpret):
  """jax-triton backend (fused_retrieval_triton): only when forced with
  ND_RETR_FUSED_BACKEND=triton.  It runs on sm75, but Triton emits no tensor-core MMA
  below sm80 and it measured 0.4-0.8x of XLA on a T4 (log §57), so auto never picks it."""
  if interpret:
    return False
  return _os.environ.get("ND_RETR_FUSED_BACKEND", "auto") == "triton"


def _cc():
  try:
    return float(getattr(jax.devices()[0], "compute_capability", "8.0"))
  except Exception:
    return 8.0


def backend_ok(half, m):
  """True when a GPU fused read of these tables has a backend that beats XLA:
  wmma (sm7x, fp16, or fp32 with the split mode), Pallas-Triton (sm80+), or a forced one."""
  mode = _os.environ.get("ND_RETR_FUSED_BACKEND", "auto")
  if mode in ("triton", "pallas", "wmma"):
    return True
  return _use_wmma(False, half, m) or (pl is not None and _cc() >= 8.0)


def _use_wmma(interpret, half, m):
  """Tensor-core CUDA backend (fused_retrieval_cuda) for fp16 reads on sm70+: Triton has
  no MMA below sm80.  ND_RETR_FUSED_BACKEND=wmma forces it, =pallas/triton disable it."""
  if interpret or half not in ("fp16", None):
    return False
  mode = _os.environ.get("ND_RETR_FUSED_BACKEND", "auto")
  if mode in ("pallas", "triton"):
    return False
  if half is None and mode != "wmma" and not _wmma_split():
    return False  # fp32 reads: hi/lo-split tensor-core kernel only when asked (ND_RETR_WMMA_SPLIT=1)
  from nanodisco import fused_retrieval_cuda as _fc
  bmc = _wmma_bmc()
  if m % bmc:
    return False
  if mode == "wmma":
    return True
  return 7.0 <= _cc() < 8.0 and _fc.available()


def _wmma_split():
  # Unset ND_RETR_WMMA_SPLIT follows ND_RETR_FUSED: with ND_RETR_FUSED unset, the only
  # route into a fused read is rule_episodic's auto mode, which uses the fp32 split kernel.
  v = _os.environ.get("ND_RETR_WMMA_SPLIT", "")
  return v == "1" or (v == "" and not _os.environ.get("ND_RETR_FUSED", ""))


def _wmma_bmc():
  return int(_os.environ.get("ND_RETR_WMMA_BMC", "16"))


def _pad16(x, axis):
  n = x.shape[axis]
  p = -(-n // 16) * 16 - n
  if not p:
    return x
  pads = [(0, 0)] * x.ndim
  pads[axis] = (0, p)
  return jnp.pad(x, pads)


def _triton_cfg(half, block_m, num_warps, num_stages):
  """Turing has 48 KiB of static shared memory per block: 32-row fp16 / 16-row fp32 blocks."""
  bm = int(_os.environ.get("ND_RETR_TRITON_BM", "32" if half else "16"))
  return bm, int(_os.environ.get("ND_RETR_TRITON_WARPS", num_warps)), int(_os.environ.get("ND_RETR_TRITON_STAGES", "1"))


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


@functools.partial(jax.jit, static_argnames=("half", "block_m", "num_warps", "num_stages", "interpret", "tcfg"))
def fused_softmax_read(q, keys, logmass, vals, half=None, block_m=128, num_warps=4,
                       num_stages=2, interpret=False, tcfg=None):
  """softmax(q @ keys^T + logmass) @ V for each V in `vals`, and 1/Z.

  q: (B,Q,K) (temperature already folded in); keys: (B,M,K); logmass: (B,M);
  vals: tuple of (B,M,V_i).  half: None (fp32 dots) or a half dtype name
  ("fp16"/"bf16"): q, keys, the exponentials and V enter the dots in that format
  with fp32 accumulation (tensor-core MMA semantics).  Returns ([(B,Q,V_i)], (B,Q,1)).
  Differentiable: tangents (and, under jax.grad, the primal) come from the XLA
  reference (reference_softmax_read); the kernels have no derivative rules.
  """
  out = _softmax_read_core(q, keys, logmass, tuple(vals),
                           (half, block_m, num_warps, num_stages, interpret, tcfg))
  return list(out[0]), out[1]


@functools.partial(jax.custom_jvp, nondiff_argnums=(4,))
def _softmax_read_core(q, keys, logmass, vals, cfg):
  res, iz = _softmax_read_impl(q, keys, logmass, vals, *cfg)
  return tuple(res), iz


@_softmax_read_core.defjvp
def _softmax_read_core_jvp(cfg, primals, tangents):
  def ref(q, keys, logmass, vals):
    res, iz = reference_softmax_read(q, keys, logmass, vals, half=cfg[0])
    return tuple(res), iz
  return jax.jvp(ref, primals, tangents)


def _softmax_read_impl(q, keys, logmass, vals, half, block_m, num_warps, num_stages, interpret, tcfg):
  hdt = {None: None, "fp16": jnp.float16, "bf16": jnp.bfloat16}[half]
  b, nq, kd = q.shape
  m = keys.shape[1]
  if _use_wmma(interpret, half, m):
    from nanodisco import fused_retrieval_cuda as _fc
    qq, kk = _pad16(q, 2), _pad16(keys, 2)
    res, iz = [], None
    for v in vals:
      oo, iz = _fc.run(qq, kk, _pad16(v, 2), logmass, bmc=_wmma_bmc(), split=half is None)[:2]
      res.append(oo[:, :nq, :v.shape[-1]])
    return res, iz[:, :nq, None]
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
  if _use_triton(interpret):
    from nanodisco import fused_retrieval_triton as _ft
    tbm, tnw, tns = tcfg or _triton_cfg(half, block_m, num_warps, num_stages)
    res, iz = [], None
    for v, w in zip(vals, vws):
      o, iz = _ft.single(q, keys, v, logmass, half, tbm, tnw, tns)
      res.append(o[:, :nq, :w])
    return res, iz[:, :nq, None]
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


# ---------------------------------------------------------------------------
# Dual read: the episodic rule reads memory twice per step with the same queries,
# before and after writing T rows (shared-QK).  The post-write table equals the
# pre-write one except in the written rows, so one pass over the slot table gives
# the pre-write read AND the post-write softmax state over the unwritten slots
# (post-write logmass, overwritten slots masked to -1e30): running max, sum and
# unnormalised value accumulator.  The written rows depend on the pre-write read,
# so they are merged afterwards (merge_written: a (B,Q,T) online-softmax step).
# HBM traffic: one read of keys+values for both reads.
_NEG = -1e30


def _dual_kernel(q_ref, k_ref, v_ref, lmo_ref, lmn_ref, *refs, block_m, n_blocks, half, maxsim):
  if maxsim:
    live_ref, oo_ref, izo_ref, mn_ref, ln_ref, an_ref, mx_ref = refs
  else:
    oo_ref, izo_ref, mn_ref, ln_ref, an_ref = refs
  q = q_ref[...]
  if half is not None:
    q = q.astype(half)
  qp = q.shape[0]
  cast = (lambda x: x.astype(half)) if half is not None else (lambda x: x.astype(jnp.float32))

  def online(m_i, l_i, acc, s, v):
    m_new = jnp.maximum(m_i, jnp.max(s, axis=1))
    alpha = jnp.exp(m_i - m_new)
    p = jnp.exp(s - m_new[:, None])
    l_new = l_i * alpha + jnp.sum(p, axis=1)
    acc = acc * alpha[:, None] + plgpu.dot(cast(p) if half is not None else p, v, allow_tf32=False)
    return m_new, l_new, acc

  def body(i, carry):
    mo, lo, ao, mn, ln, an, mx = carry
    sl = pl.ds(i * block_m, block_m)
    k = cast(k_ref[sl, :])
    v = cast(v_ref[sl, :])
    sim = plgpu.dot(q, k, trans_b=True, allow_tf32=False)  # (QP, BM) fp32
    mo, lo, ao = online(mo, lo, ao, sim + lmo_ref[sl][None, :], v)
    mn, ln, an = online(mn, ln, an, sim + lmn_ref[sl][None, :], v)
    if maxsim:  # max similarity over the live slots (novelty)
      mx = jnp.maximum(mx, jnp.max(jnp.where(live_ref[sl][None, :] > 0, sim, -jnp.inf), axis=1))
    return mo, lo, ao, mn, ln, an, mx

  vp = oo_ref.shape[-1]
  m0 = jnp.full((qp,), -jnp.inf, jnp.float32)
  l0 = jnp.zeros((qp,), jnp.float32)
  a0 = jnp.zeros((qp, vp), jnp.float32)
  mo, lo, ao, mn, ln, an, mx = jax.lax.fori_loop(0, n_blocks, body, (m0, l0, a0, m0, l0, a0, m0))
  if maxsim:
    mx_ref[...] = mx
  inv_o = 1.0 / lo
  oo_ref[...] = ao * inv_o[:, None]
  izo_ref[...] = inv_o
  mn_ref[...] = mn
  ln_ref[...] = ln
  an_ref[...] = an


@functools.partial(jax.jit, static_argnames=("half", "block_m", "num_warps", "num_stages", "interpret", "tcfg"))
def fused_dual_read(q, keys, vals, lm_old, lm_new, written, live=None, half=None, block_m=128,
                    num_warps=4, num_stages=2, interpret=False, tcfg=None):
  """Pre-write read + post-write partial softmax state, one pass over the table.

  q: (B,Q,K); keys (B,M,K), vals (B,M,V): PRE-write tables; lm_old / lm_new (B,M):
  pre-/post-write log masses; written (B,M) bool: slots overwritten this step.
  Returns (val_old (B,Q,V), inv_z_old (B,Q,1), state) where state = (m, l, acc) is
  the post-write online-softmax state over the unwritten slots, for merge_written.
  live (B,M) bool, optional: also return the per-query max of q.k over the live
  slots (-inf if none), (B,Q), as a 4th result.
  """
  lm_new_m = jnp.where(written, _NEG, lm_new.astype(jnp.float32))
  live_f = (live.astype(jnp.float32) if live is not None
            else jnp.zeros(lm_old.shape, jnp.float32))
  return _dual_read_core(q, keys, vals, lm_old.astype(jnp.float32), lm_new_m, live_f,
                         (half, block_m, num_warps, num_stages, interpret, tcfg, live is not None))


def reference_dual_read(q, keys, vals, lm_old, lm_new_m, live_f, half=None, has_live=False):
  """The unfused XLA equivalent of the dual kernel (lm_new_m: written slots already -1e30)."""
  hdt = {None: None, "fp16": jnp.float16, "bf16": jnp.bfloat16}[half]
  if hdt is None:
    sim = jnp.einsum("bqk,bmk->bqm", q, keys.astype(jnp.float32))
    pv = lambda e: jnp.einsum("bqm,bmv->bqv", e, vals.astype(jnp.float32))
  else:
    sim = jnp.einsum("bqk,bmk->bqm", q.astype(hdt), keys.astype(hdt), preferred_element_type=jnp.float32)
    pv = lambda e: jnp.einsum("bqm,bmv->bqv", e.astype(hdt), vals.astype(hdt),
                              preferred_element_type=jnp.float32)
  so = sim + lm_old[:, None, :]
  e = jnp.exp(so - jnp.max(so, axis=-1, keepdims=True))
  z = jnp.sum(e, axis=-1, keepdims=True)
  sn = sim + lm_new_m[:, None, :]
  mn = jnp.max(sn, axis=-1)
  en = jnp.exp(sn - mn[..., None])
  res = (pv(e) / z, 1.0 / z, (mn, jnp.sum(en, axis=-1), pv(en)))
  if has_live:
    res = res + (jnp.max(jnp.where(live_f[:, None, :] > 0, sim, -jnp.inf), axis=-1),)
  return res


@functools.partial(jax.custom_jvp, nondiff_argnums=(6,))
def _dual_read_core(q, keys, vals, lm_old, lm_new_m, live_f, cfg):
  return _dual_read_impl(q, keys, vals, lm_old, lm_new_m, live_f, *cfg)


@_dual_read_core.defjvp
def _dual_read_core_jvp(cfg, primals, tangents):
  # the kernels have no derivative rules: differentiate the XLA reference
  return jax.jvp(lambda *a: reference_dual_read(*a, half=cfg[0], has_live=cfg[6]), primals, tangents)


def _dual_read_impl(q, keys, vals, lm_old, lm_new, live_f, half, block_m, num_warps, num_stages,
                    interpret, tcfg, has_live):
  live = live_f if has_live else None
  hdt = {None: None, "fp16": jnp.float16, "bf16": jnp.bfloat16}[half]
  b, nq, kd = q.shape
  m = keys.shape[1]
  vd = vals.shape[-1]
  if _use_wmma(interpret, half, m):
    from nanodisco import fused_retrieval_cuda as _fc
    oo, izo, mn, ln, an, mx = _fc.run(_pad16(q, 2), _pad16(keys, 2), _pad16(vals, 2), lm_old, lm_new,
                                      live, bmc=_wmma_bmc(), split=half is None)
    res = (oo[:, :nq, :vd], izo[:, :nq, None], (mn[:, :nq], ln[:, :nq], an[:, :nq, :vd]))
    return res + ((mx[:, :nq],) if live is not None else ())
  bm = min(block_m, m)
  assert m % bm == 0, (m, bm)
  qp, kp, vp = (max(16, _next_pow2(x)) for x in (nq, kd, vd))
  if qp != nq or kp != kd:
    q = jnp.pad(q, ((0, 0), (0, qp - nq), (0, kp - kd)))
  keys = jnp.pad(keys, ((0, 0), (0, 0), (0, kp - kd))) if kp != kd else keys
  vals = jnp.pad(vals, ((0, 0), (0, 0), (0, vp - vd))) if vp != vd else vals
  maxsim = live is not None
  if _use_triton(interpret):
    from nanodisco import fused_retrieval_triton as _ft
    tbm, tnw, tns = tcfg or _triton_cfg(half, block_m, num_warps, num_stages)
    oo, izo, mn, ln, an, mx = _ft.dual(q, keys, vals, lm_old, lm_new, live, half, tbm, tnw, tns)
    res = (oo[:, :nq, :vd], izo[:, :nq, None], (mn[:, :nq], ln[:, :nq], an[:, :nq, :vd]))
    return res + ((mx[:, :nq],) if maxsim else ())
  kernel = functools.partial(_dual_kernel, block_m=bm, n_blocks=m // bm, half=hdt, maxsim=maxsim)
  row = pl.BlockSpec((None, m), lambda i: (i, 0))
  in_specs = [pl.BlockSpec((None, qp, kp), lambda i: (i, 0, 0)),
              pl.BlockSpec((None, m, kp), lambda i: (i, 0, 0)),
              pl.BlockSpec((None, m, vp), lambda i: (i, 0, 0)),
              row, row] + ([row] if maxsim else [])
  vec = pl.BlockSpec((None, qp), lambda i: (i, 0))
  mat = pl.BlockSpec((None, qp, vp), lambda i: (i, 0, 0))
  out_specs = [mat, vec, vec, vec, mat] + ([vec] if maxsim else [])
  f32 = jnp.float32
  out_shape = [jax.ShapeDtypeStruct((b, qp, vp), f32), jax.ShapeDtypeStruct((b, qp), f32),
               jax.ShapeDtypeStruct((b, qp), f32), jax.ShapeDtypeStruct((b, qp), f32),
               jax.ShapeDtypeStruct((b, qp, vp), f32)] + ([jax.ShapeDtypeStruct((b, qp), f32)] if maxsim else [])
  kw = {}
  if not interpret:
    kw["compiler_params"] = plgpu.CompilerParams(num_warps=num_warps, num_stages=num_stages)
  args = (q, keys, vals, lm_old, lm_new) + ((live.astype(f32),) if maxsim else ())
  outs = pl.pallas_call(kernel, grid=(b,), in_specs=in_specs, out_specs=out_specs,
                        out_shape=out_shape, interpret=interpret, **kw)(*args)
  oo, izo, mn, ln, an = outs[:5]
  res = (oo[:, :nq, :vd], izo[:, :nq, None], (mn[:, :nq], ln[:, :nq], an[:, :nq, :vd]))
  return res + ((outs[5][:, :nq],) if maxsim else ())


def merge_written(state, sim_w, wlm, wvals, half=None):
  """Fold the T written rows into a post-write online-softmax state.

  state: (m (B,Q), l (B,Q), acc (B,Q,V)) from fused_dual_read; sim_w (B,Q,T): q . wkeys;
  wlm (B,T): written rows' log masses; wvals (B,T,V).  Returns (val (B,Q,V), inv_z (B,Q,1)).
  """
  m_n, l_n, acc_n = state
  s = sim_w + wlm[:, None, :].astype(jnp.float32)
  m = jnp.maximum(m_n, jnp.max(s, axis=-1))
  a = jnp.exp(m_n - m)
  p = jnp.exp(s - m[..., None])
  l = l_n * a + jnp.sum(p, axis=-1)
  if half is None:
    pv = jnp.einsum("bqt,btv->bqv", p, wvals.astype(jnp.float32))
  else:
    hdt = {"fp16": jnp.float16, "bf16": jnp.bfloat16}[half]
    pv = jnp.einsum("bqt,btv->bqv", p.astype(hdt), wvals.astype(hdt), preferred_element_type=jnp.float32)
  acc = acc_n * a[..., None] + pv
  inv = 1.0 / l
  return acc * inv[..., None], inv[..., None]
