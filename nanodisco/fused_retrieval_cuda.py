"""Tensor-core (WMMA) fused retrieval kernels for Turing and newer GPUs (T4 = sm75).

Triton emits no tensor-core MMA below sm80 and XLA refuses Pallas-Triton there, so
the fused reads of nanodisco/fused_retrieval.py would run on FMA units on a T4.
These are the same two kernels (single read; dual read = pre-write read + post-write
partial state + optional novelty max) hand-written in CUDA C++ with nvcuda::wmma
fp16 m16n16k16 tiles (fp32 accumulation), compiled to PTX at first use with NVRTC
(`pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12`), and launched
through jaxlib's `triton_kernel_call` custom call (it launches any PTX kernel whose
parameters are the operand buffers followed by the result buffers).

Layout: one thread block per memory instance b, one warp per 16 query rows (so Q is
padded only to a multiple of 16), slot chunks of BMC rows staged in shared memory
as fp16.  Per chunk: S = Q K^T on tensor cores -> shared; row-wise online softmax
(2 lanes per row) writes P (fp16) and the rescale factors; accumulator fragments are
rescaled through a row-index fragment, then O += P V on tensor cores.

Value semantics: q, keys, values and the softmax weights enter the MMAs as fp16 with
fp32 accumulation (ND_RETR_DTYPE=fp16 + ND_RETR_NATIVE=1 semantics); the softmax
statistics are fp32.  Used by fused_retrieval when ND_RETR_FUSED_BACKEND=wmma (or
auto on sm75-sm79 with NVRTC available) and the read is half precision.
"""
from __future__ import annotations

import ctypes
import functools
import glob
import os
import re
import zlib

import jax
import jax.numpy as jnp
import numpy as np
import jax.extend as jex
from jax._src import core as _jcore
from jax.interpreters import mlir

CUDA_SRC = r"""
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;

#ifndef KD
#define KD 64
#endif
#ifndef VD
#define VD 64
#endif
#ifndef NW
#define NW 5
#endif
#ifndef BMC
#define BMC 32
#endif
#ifndef MSLOTS
#define MSLOTS 1024
#endif
#ifndef DUAL
#define DUAL 1
#endif
#ifndef MAXSIM
#define MAXSIM 0
#endif
#ifndef TIN
#define TIN float
#endif
#define QP (16 * NW)
#define NT (32 * NW)
#define NEG_INF (-__int_as_float(0x7f800000))

__device__ __forceinline__ __half to_h(float x) { return __float2half_rn(x); }
__device__ __forceinline__ __half to_h(__half x) { return x; }
// 4 consecutive elements -> 4 halves in shared (16-byte fp32 / 8-byte fp16 loads)
__device__ __forceinline__ void load4(const float* __restrict__ src, __half* dst) {
  const float4 v = *reinterpret_cast<const float4*>(src);
  reinterpret_cast<__half2*>(dst)[0] = __floats2half2_rn(v.x, v.y);
  reinterpret_cast<__half2*>(dst)[1] = __floats2half2_rn(v.z, v.w);
}
__device__ __forceinline__ void load4(const __half* __restrict__ src, __half* dst) {
  *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
}
#ifndef VEC4
#define VEC4 1
#endif
// SPLIT: fp32 operands as fp16 hi+lo pairs, 3 MMAs per product (hh + hl + lh): ~2^-22
// relative error, i.e. near-fp32 reads on fp16 tensor cores.  P is scaled by PSCALE before
// the split so small probabilities stay out of the fp16 subnormal range.
#ifndef SPLIT
#define SPLIT 0
#endif
#define NSPL (SPLIT ? 2 : 1)
#define QLD (KD * NSPL)
#define PSCALE 16384.0f
// PREFETCH: the next chunk's K/V are loaded into registers while this chunk computes
// (sm75 has no cp.async), hiding global-memory latency behind the MMAs and the softmax.
#ifndef PREFETCH
#define PREFETCH 1
#endif
#define NLK ((BMC * KD / 4 + NT - 1) / NT)
#define NLV ((BMC * VD / 4 + NT - 1) / NT)
template <typename T> struct Vec4;
template <> struct Vec4<float> { typedef float4 type; };
template <> struct Vec4<__half> { typedef uint2 type; };
typedef Vec4<TIN>::type tin4;
__device__ __forceinline__ void st4(const float4 v, __half* hi, __half* lo) {
#if SPLIT
  const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
  const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
  reinterpret_cast<__half2*>(hi)[0] = h0;
  reinterpret_cast<__half2*>(hi)[1] = h1;
  reinterpret_cast<__half2*>(lo)[0] = __floats2half2_rn(v.x - f0.x, v.y - f0.y);
  reinterpret_cast<__half2*>(lo)[1] = __floats2half2_rn(v.z - f1.x, v.w - f1.y);
#else
  reinterpret_cast<__half2*>(hi)[0] = __floats2half2_rn(v.x, v.y);
  reinterpret_cast<__half2*>(hi)[1] = __floats2half2_rn(v.z, v.w);
#endif
}
__device__ __forceinline__ void st4(const uint2 v, __half* hi, __half* lo) {
  *reinterpret_cast<uint2*>(hi) = v;
}
__device__ __forceinline__ void split4(const float* __restrict__ src, __half* hi, __half* lo) {
  const float4 v = *reinterpret_cast<const float4*>(src);
  const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
  const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
  reinterpret_cast<__half2*>(hi)[0] = h0;
  reinterpret_cast<__half2*>(hi)[1] = h1;
  reinterpret_cast<__half2*>(lo)[0] = __floats2half2_rn(v.x - f0.x, v.y - f0.y);
  reinterpret_cast<__half2*>(lo)[1] = __floats2half2_rn(v.z - f1.x, v.w - f1.y);
}

extern "C" __global__ void __launch_bounds__(NT) nd_retr(
    const __half* __restrict__ q, const TIN* __restrict__ keys, const TIN* __restrict__ vals,
    const float* __restrict__ lmo, const float* __restrict__ lmn, const float* __restrict__ live,
    float* __restrict__ oo, float* __restrict__ izo, float* __restrict__ mn_out,
    float* __restrict__ ln_out, float* __restrict__ an_out, float* __restrict__ mx_out) {
  __shared__ __align__(32) __half Ks[BMC][KD + 8];
  __shared__ __align__(32) __half Vs[BMC][VD + 8];
  __shared__ __align__(32) float Ss[NW][16][BMC + 4];
  __shared__ __align__(32) __half Po[NW][16][BMC + 8];
#if SPLIT
  __shared__ __align__(32) __half Ksl[BMC][KD + 8];
  __shared__ __align__(32) __half Vsl[BMC][VD + 8];
  __shared__ __align__(32) __half Pol[NW][16][BMC + 8];
#endif
#if DUAL
  __shared__ __align__(32) __half Pn[NW][16][BMC + 8];
#if SPLIT
  __shared__ __align__(32) __half Pnl[NW][16][BMC + 8];
#endif
  __shared__ float lmn_s[BMC];
  __shared__ float alpha_n[NW][16];
#endif
#if MAXSIM
  __shared__ float live_s[BMC];
#endif
  __shared__ float lmo_s[BMC];
  __shared__ float alpha_o[NW][16];
  __shared__ __align__(32) float rowid[16][16];

  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 1;          // row of this lane pair
  const int c0 = (lane & 1) * (BMC / 2);

  for (int e = tid; e < 256; e += NT) rowid[e >> 4][e & 15] = (float)(e >> 4);

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qf[KD / 16];
  const __half* qw = q + ((size_t)b * QP + w * 16) * QLD;
#pragma unroll
  for (int kk = 0; kk < KD / 16; ++kk) wmma::load_matrix_sync(qf[kk], qw + kk * 16, QLD);
#if SPLIT
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qfl[KD / 16];
#pragma unroll
  for (int kk = 0; kk < KD / 16; ++kk) wmma::load_matrix_sync(qfl[kk], qw + KD + kk * 16, QLD);
#endif

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> Oo[VD / 16];
#pragma unroll
  for (int t = 0; t < VD / 16; ++t) wmma::fill_fragment(Oo[t], 0.0f);
#if DUAL
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> On[VD / 16];
#pragma unroll
  for (int t = 0; t < VD / 16; ++t) wmma::fill_fragment(On[t], 0.0f);
  float m_n = NEG_INF, l_n = 0.0f;
#endif
  float m_o = NEG_INF, l_o = 0.0f;
#if MAXSIM
  float mx = NEG_INF;
#endif
  __syncthreads();
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> rowf;
  wmma::load_matrix_sync(rowf, &rowid[0][0], 16, wmma::mem_row_major);

  const TIN* kb = keys + (size_t)b * MSLOTS * KD;
  const TIN* vb = vals + (size_t)b * MSLOTS * VD;
#if PREFETCH
  tin4 kreg[NLK], vreg[NLV];
#pragma unroll
  for (int i = 0; i < NLK; ++i) {
    const int e = 4 * (tid + i * NT);
    if (e < BMC * KD) kreg[i] = *reinterpret_cast<const tin4*>(kb + e);
  }
#pragma unroll
  for (int i = 0; i < NLV; ++i) {
    const int e = 4 * (tid + i * NT);
    if (e < BMC * VD) vreg[i] = *reinterpret_cast<const tin4*>(vb + e);
  }
#endif
  for (int m0 = 0; m0 < MSLOTS; m0 += BMC) {
    __syncthreads();  // previous chunk fully consumed
#if PREFETCH
#pragma unroll
    for (int i = 0; i < NLK; ++i) {
      const int e = 4 * (tid + i * NT);
#if SPLIT
      if (e < BMC * KD) st4(kreg[i], &Ks[e / KD][e % KD], &Ksl[e / KD][e % KD]);
#else
      if (e < BMC * KD) st4(kreg[i], &Ks[e / KD][e % KD], nullptr);
#endif
    }
#pragma unroll
    for (int i = 0; i < NLV; ++i) {
      const int e = 4 * (tid + i * NT);
#if SPLIT
      if (e < BMC * VD) st4(vreg[i], &Vs[e / VD][e % VD], &Vsl[e / VD][e % VD]);
#else
      if (e < BMC * VD) st4(vreg[i], &Vs[e / VD][e % VD], nullptr);
#endif
    }
    if (m0 + BMC < MSLOTS) {
#pragma unroll
      for (int i = 0; i < NLK; ++i) {
        const int e = 4 * (tid + i * NT);
        if (e < BMC * KD) kreg[i] = *reinterpret_cast<const tin4*>(kb + (size_t)(m0 + BMC) * KD + e);
      }
#pragma unroll
      for (int i = 0; i < NLV; ++i) {
        const int e = 4 * (tid + i * NT);
        if (e < BMC * VD) vreg[i] = *reinterpret_cast<const tin4*>(vb + (size_t)(m0 + BMC) * VD + e);
      }
    }
#elif SPLIT
    for (int e = 4 * tid; e < BMC * KD; e += 4 * NT)
      split4(kb + (size_t)m0 * KD + e, &Ks[e / KD][e % KD], &Ksl[e / KD][e % KD]);
    for (int e = 4 * tid; e < BMC * VD; e += 4 * NT)
      split4(vb + (size_t)m0 * VD + e, &Vs[e / VD][e % VD], &Vsl[e / VD][e % VD]);
#elif VEC4
    for (int e = 4 * tid; e < BMC * KD; e += 4 * NT) load4(kb + (size_t)m0 * KD + e, &Ks[e / KD][e % KD]);
    for (int e = 4 * tid; e < BMC * VD; e += 4 * NT) load4(vb + (size_t)m0 * VD + e, &Vs[e / VD][e % VD]);
#else
    for (int e = tid; e < BMC * KD; e += NT) Ks[e / KD][e % KD] = to_h(kb[(size_t)m0 * KD + e]);
    for (int e = tid; e < BMC * VD; e += NT) Vs[e / VD][e % VD] = to_h(vb[(size_t)m0 * VD + e]);
#endif
    for (int e = tid; e < BMC; e += NT) {
      lmo_s[e] = lmo[(size_t)b * MSLOTS + m0 + e];
#if DUAL
      lmn_s[e] = lmn[(size_t)b * MSLOTS + m0 + e];
#endif
#if MAXSIM
      live_s[e] = live[(size_t)b * MSLOTS + m0 + e];
#endif
    }
    __syncthreads();

    // S = Q K^T for this warp's 16 rows
#pragma unroll
    for (int j = 0; j < BMC / 16; ++j) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
      wmma::fill_fragment(sf, 0.0f);
#pragma unroll
      for (int kk = 0; kk < KD / 16; ++kk) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kf;
        wmma::load_matrix_sync(kf, &Ks[j * 16][kk * 16], KD + 8);
        wmma::mma_sync(sf, qf[kk], kf, sf);
#if SPLIT
        wmma::mma_sync(sf, qfl[kk], kf, sf);
        wmma::load_matrix_sync(kf, &Ksl[j * 16][kk * 16], KD + 8);
        wmma::mma_sync(sf, qf[kk], kf, sf);
#endif
      }
      wmma::store_matrix_sync(&Ss[w][0][j * 16], sf, BMC + 4, wmma::mem_row_major);
    }
    __syncwarp();

    // online softmax statistics, two lanes per row
    float cmo = NEG_INF;
#if DUAL
    float cmn = NEG_INF;
#endif
#if MAXSIM
    float cmx = NEG_INF;
#endif
    for (int c = c0; c < c0 + BMC / 2; ++c) {
      const float s = Ss[w][r][c];
      cmo = fmaxf(cmo, s + lmo_s[c]);
#if DUAL
      cmn = fmaxf(cmn, s + lmn_s[c]);
#endif
#if MAXSIM
      if (live_s[c] > 0.0f) cmx = fmaxf(cmx, s);
#endif
    }
    cmo = fmaxf(cmo, __shfl_xor_sync(0xffffffffu, cmo, 1));
    const float mnew_o = fmaxf(m_o, cmo);
    const float a_o = expf(m_o - mnew_o);
    float so = 0.0f;
#if DUAL
    cmn = fmaxf(cmn, __shfl_xor_sync(0xffffffffu, cmn, 1));
    const float mnew_n = fmaxf(m_n, cmn);
    const float a_n = expf(m_n - mnew_n);
    float sn = 0.0f;
#endif
    for (int c = c0; c < c0 + BMC / 2; ++c) {
      const float s = Ss[w][r][c];
      const float po = expf(s + lmo_s[c] - mnew_o);
#if SPLIT
      {
        const float ps = po * PSCALE;
        const __half h = __float2half_rn(ps);
        Po[w][r][c] = h;
        Pol[w][r][c] = __float2half_rn(ps - __half2float(h));
      }
#else
      Po[w][r][c] = __float2half_rn(po);
#endif
      so += po;
#if DUAL
      const float pn = expf(s + lmn_s[c] - mnew_n);
#if SPLIT
      {
        const float ps = pn * PSCALE;
        const __half h = __float2half_rn(ps);
        Pn[w][r][c] = h;
        Pnl[w][r][c] = __float2half_rn(ps - __half2float(h));
      }
#else
      Pn[w][r][c] = __float2half_rn(pn);
#endif
      sn += pn;
#endif
    }
    so += __shfl_xor_sync(0xffffffffu, so, 1);
    l_o = l_o * a_o + so;
    m_o = mnew_o;
#if DUAL
    sn += __shfl_xor_sync(0xffffffffu, sn, 1);
    l_n = l_n * a_n + sn;
    m_n = mnew_n;
#endif
#if MAXSIM
    cmx = fmaxf(cmx, __shfl_xor_sync(0xffffffffu, cmx, 1));
    mx = fmaxf(mx, cmx);
#endif
    if ((lane & 1) == 0) {
      alpha_o[w][r] = a_o;
#if DUAL
      alpha_n[w][r] = a_n;
#endif
    }
    __syncwarp();

    // rescale the accumulators, then O += P V
#pragma unroll
    for (int t = 0; t < VD / 16; ++t) {
#pragma unroll
      for (int i = 0; i < Oo[t].num_elements; ++i) {
        const int rr = (int)rowf.x[i];
        Oo[t].x[i] *= alpha_o[w][rr];
#if DUAL
        On[t].x[i] *= alpha_n[w][rr];
#endif
      }
    }
#pragma unroll
    for (int kk = 0; kk < BMC / 16; ++kk) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pof;
      wmma::load_matrix_sync(pof, &Po[w][0][kk * 16], BMC + 8);
#if DUAL
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pnf;
      wmma::load_matrix_sync(pnf, &Pn[w][0][kk * 16], BMC + 8);
#endif
#if SPLIT
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> polf;
      wmma::load_matrix_sync(polf, &Pol[w][0][kk * 16], BMC + 8);
#if DUAL
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pnlf;
      wmma::load_matrix_sync(pnlf, &Pnl[w][0][kk * 16], BMC + 8);
#endif
#endif
#pragma unroll
      for (int t = 0; t < VD / 16; ++t) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vf;
        wmma::load_matrix_sync(vf, &Vs[kk * 16][t * 16], VD + 8);
        wmma::mma_sync(Oo[t], pof, vf, Oo[t]);
#if DUAL
        wmma::mma_sync(On[t], pnf, vf, On[t]);
#endif
#if SPLIT
        wmma::mma_sync(Oo[t], polf, vf, Oo[t]);
#if DUAL
        wmma::mma_sync(On[t], pnlf, vf, On[t]);
#endif
        wmma::load_matrix_sync(vf, &Vsl[kk * 16][t * 16], VD + 8);
        wmma::mma_sync(Oo[t], pof, vf, Oo[t]);
#if DUAL
        wmma::mma_sync(On[t], pnf, vf, On[t]);
#endif
#endif
      }
    }
  }

  // epilogue
  const float inv_o = 1.0f / l_o;
  __syncwarp();
#if SPLIT
  if ((lane & 1) == 0) alpha_o[w][r] = inv_o * (1.0f / PSCALE);
#else
  if ((lane & 1) == 0) alpha_o[w][r] = inv_o;
#endif
  __syncwarp();
  float* oow = oo + ((size_t)b * QP + w * 16) * VD;
#pragma unroll
  for (int t = 0; t < VD / 16; ++t) {
#pragma unroll
    for (int i = 0; i < Oo[t].num_elements; ++i) Oo[t].x[i] *= alpha_o[w][(int)rowf.x[i]];
    wmma::store_matrix_sync(oow + t * 16, Oo[t], VD, wmma::mem_row_major);
  }
  const size_t row = (size_t)b * QP + w * 16 + r;
  if ((lane & 1) == 0) {
    izo[row] = inv_o;
#if DUAL
    mn_out[row] = m_n;
    ln_out[row] = l_n;
#endif
#if MAXSIM
    mx_out[row] = mx;
#endif
  }
#if DUAL
  float* anw = an_out + ((size_t)b * QP + w * 16) * VD;
#pragma unroll
  for (int t = 0; t < VD / 16; ++t) {
#if SPLIT
#pragma unroll
    for (int i = 0; i < On[t].num_elements; ++i) On[t].x[i] *= (1.0f / PSCALE);
#endif
    wmma::store_matrix_sync(anw + t * 16, On[t], VD, wmma::mem_row_major);
  }
#endif
}
"""

_PTX_VERSION = os.environ.get("ND_WMMA_PTX_VERSION", "7.0")  # lowered so older drivers can JIT it


def _find_lib(names):
  cands = []
  try:
    import nvidia  # type: ignore
    for base in nvidia.__path__:
      for n in names:
        cands += glob.glob(os.path.join(base, "**", n), recursive=True)
  except Exception:
    pass
  for d in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
    for n in names:
      cands += glob.glob(os.path.join(d, n))
  return cands


def _include_dirs():
  """CUDA header dirs for NVRTC: mma.h + crt/mma.h + cuda_fp16.h (pip CUDA packages split
  them; the triton wheel also bundles a full set)."""
  cands = []
  try:
    import nvidia  # type: ignore
    for base in nvidia.__path__:
      cands += glob.glob(os.path.join(base, "*", "include"))
  except Exception:
    pass
  try:
    import triton  # type: ignore
    cands.append(os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "include"))
  except Exception:
    pass
  cands.append("/usr/local/cuda/include")
  dirs = [d for d in cands if os.path.isdir(d) and any(
      os.path.exists(os.path.join(d, f)) for f in ("mma.h", "crt/mma.h", "cuda_fp16.h"))]
  need = ("mma.h", "crt/mma.h", "cuda_fp16.h")
  if not all(any(os.path.exists(os.path.join(d, f)) for d in dirs) for f in need):
    return []
  return dirs


@functools.lru_cache(maxsize=None)
def _nvrtc():
  for path in _find_lib(["libnvrtc.so.12", "libnvrtc.so", "libnvrtc.so.*"]):
    try:
      return ctypes.CDLL(path)
    except OSError:
      continue
  return None


def available():
  return _nvrtc() is not None and bool(_include_dirs())


@functools.lru_cache(maxsize=None)
def compile_ptx(kd, vd, nw, bmc, mslots, dual, maxsim, tin, arch=75, split=False, vec4=True, prefetch=True):
  """CUDA source -> PTX text (NVRTC), with the .version line lowered to _PTX_VERSION."""
  lib = _nvrtc()
  if lib is None:
    raise RuntimeError("NVRTC not found: pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12")
  prog = ctypes.c_void_p()
  src = CUDA_SRC.encode()
  rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src, b"nd_retr.cu", 0, None, None)
  if rc != 0:
    raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
  opts = [f"--gpu-architecture=compute_{arch}", "--std=c++17", "-default-device",
          f"-DKD={kd}", f"-DVD={vd}", f"-DNW={nw}", f"-DBMC={bmc}", f"-DMSLOTS={mslots}",
          f"-DDUAL={int(dual)}", f"-DMAXSIM={int(maxsim)}", f"-DTIN={tin}",
          f"-DVEC4={int(vec4)}", f"-DSPLIT={int(split)}", f"-DPREFETCH={int(prefetch)}"]
  opts += [f"--include-path={d}" for d in _include_dirs()]
  copts = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
  rc = lib.nvrtcCompileProgram(prog, len(opts), copts)
  logsize = ctypes.c_size_t()
  lib.nvrtcGetProgramLogSize(prog, ctypes.byref(logsize))
  log = ctypes.create_string_buffer(logsize.value)
  lib.nvrtcGetProgramLog(prog, log)
  if rc != 0:
    raise RuntimeError("NVRTC compile failed:\n" + log.value.decode(errors="replace"))
  size = ctypes.c_size_t()
  lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
  buf = ctypes.create_string_buffer(size.value)
  lib.nvrtcGetPTX(prog, buf)
  lib.nvrtcDestroyProgram(ctypes.byref(prog))
  ptx = buf.value.decode()
  if _PTX_VERSION:
    ptx = re.sub(r"^\.version\s+\d+\.\d+", f".version {_PTX_VERSION}", ptx, count=1, flags=re.M)
  return ptx


# ---------------------------------------------------------------------------- JAX glue
_p = jex.core.Primitive("nd_wmma_retrieval")
_p.multiple_results = True


def _abstract(*avals, cfg):
  b = avals[0].shape[0]
  qp, vd = cfg["qp"], cfg["vd"]
  f32 = jnp.float32
  return [_jcore.ShapedArray((b, qp, vd), f32), _jcore.ShapedArray((b, qp), f32),
          _jcore.ShapedArray((b, qp), f32), _jcore.ShapedArray((b, qp), f32),
          _jcore.ShapedArray((b, qp, vd), f32), _jcore.ShapedArray((b, qp), f32)]


def _abstract_eval(*avals, cfg):
  return _abstract(*avals, cfg=dict(cfg))


_p.def_abstract_eval(_abstract_eval)


def _lowering(ctx, *args, cfg):
  from jaxlib import gpu_triton as gt
  cfg = dict(cfg)
  b = ctx.avals_in[0].shape[0]
  ptx = compile_ptx(cfg["kd"], cfg["vd"], cfg["nw"], cfg["bmc"], cfg["m"], cfg["dual"], cfg["maxsim"],
                    cfg["tin"], cfg["arch"], cfg.get("split", False), cfg.get("vec4", True),
                    cfg.get("prefetch", True))
  kernel = gt.TritonKernel("nd_retr", cfg["nw"], 1, 0, ptx, "", cfg["arch"])
  params = [gt.create_array_parameter(0, 16) for _ in range(len(ctx.avals_in) + len(ctx.avals_out))]
  call = gt.TritonKernelCall(kernel, b, 1, 1, params)
  proto = call.to_proto("nd_wmma_retrieval", b"")
  rule = jax.ffi.ffi_lowering("triton_kernel_call_ffi", api_version=4)
  return rule(ctx, *args, opaque=zlib.compress(proto))


mlir.register_lowering(_p, _lowering, platform="cuda")


@functools.lru_cache(maxsize=None)
def _call(cfg_items):
  cfg = dict(cfg_items)

  def call(q, keys, vals, lmo, lmn, live):
    return list(_p.bind(q, keys, vals, lmo, lmn, live, cfg=cfg_items))

  from nanodisco.fused_retrieval_triton import _flat_vmap
  return _flat_vmap(call)


def _arch():
  try:
    return int(round(float(getattr(jax.devices()[0], "compute_capability", "7.5")) * 10))
  except Exception:
    return 75


def run(q, keys, vals, lm_old, lm_new=None, live=None, bmc=16, split=False):
  """q (B,Q,K) any float; keys (B,M,K), vals (B,M,V) fp32 or fp16; K, V multiples of 16;
  M % bmc == 0.  Returns (oo (B,Q,V), izo (B,Q), mn, ln, an, mx) with Q padded to 16*nw
  (callers slice); mn/ln/an only meaningful when lm_new is given, mx when live is."""
  b, nq, kd = q.shape
  m, vd = keys.shape[1], vals.shape[-1]
  nw = -(-nq // 16)
  qp = 16 * nw
  if split:  # fp32 operands as fp16 hi+lo pairs (near-fp32 accuracy on tensor cores)
    q32 = q.astype(jnp.float32)
    qhi = q32.astype(jnp.float16)
    qh = jnp.concatenate([qhi, (q32 - qhi.astype(jnp.float32)).astype(jnp.float16)], axis=-1)
    keys = keys.astype(jnp.float32)
  else:
    qh = q.astype(jnp.float16)
  qh = jnp.pad(qh, ((0, 0), (0, qp - nq), (0, 0)))
  tin = "__half" if keys.dtype == jnp.float16 else "float"
  if tin == "float":
    keys, vals = keys.astype(jnp.float32), vals.astype(jnp.float32)
  else:
    vals = vals.astype(jnp.float16)
  dual = lm_new is not None
  maxsim = live is not None
  lmo = lm_old.astype(jnp.float32)
  lmn = lm_new.astype(jnp.float32) if dual else lmo
  lv = live.astype(jnp.float32) if maxsim else lmo
  cfg = (("kd", kd), ("vd", vd), ("nw", nw), ("bmc", bmc), ("m", m), ("dual", dual), ("maxsim", maxsim),
         ("tin", tin), ("arch", _arch()), ("qp", qp), ("split", bool(split)),
         ("vec4", os.environ.get("ND_RETR_WMMA_VEC4", "1") == "1"),
         ("prefetch", os.environ.get("ND_RETR_WMMA_PREFETCH", "1") == "1"))
  return tuple(_call(cfg)(qh, keys, vals, lmo, lmn, lv))
