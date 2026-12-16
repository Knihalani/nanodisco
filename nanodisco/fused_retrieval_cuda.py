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
  const __half* qw = q + (((size_t)b * gridDim.y + blockIdx.y) * QP + w * 16) * QLD;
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
  float* oow = oo + (((size_t)b * gridDim.y + blockIdx.y) * QP + w * 16) * VD;
#pragma unroll
  for (int t = 0; t < VD / 16; ++t) {
#pragma unroll
    for (int i = 0; i < Oo[t].num_elements; ++i) Oo[t].x[i] *= alpha_o[w][(int)rowf.x[i]];
    wmma::store_matrix_sync(oow + t * 16, Oo[t], VD, wmma::mem_row_major);
  }
  const size_t row = ((size_t)b * gridDim.y + blockIdx.y) * QP + w * 16 + r;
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
  float* anw = an_out + (((size_t)b * gridDim.y + blockIdx.y) * QP + w * 16) * VD;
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

CUDA_SRC_MMA = r"""
// Register-resident flash read with raw mma.sync.m16n8k8 (sm75+).  The S accumulator layout
// equals the A-operand layout of P, so the online softmax runs in registers (quad shuffles)
// with no shared-memory round trip for S, P or the row scales.
#include <cuda_fp16.h>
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
#ifndef SPLIT
#define SPLIT 0
#endif
#ifndef PREFETCH
#define PREFETCH 1
#endif
#define QP (16 * NW)
#define NT (32 * NW)
#define NSPL (SPLIT ? 2 : 1)
#define QLD (KD * NSPL)
#define PSCALE 16384.0f
#define NEG_INF (-__int_as_float(0x7f800000))
// FASTEXP: ex2.approx-based __expf (2 instructions vs ~8; <= ~1e-6 relative error for the
// arguments here, which are <= 0)
#ifndef FASTEXP
#define FASTEXP 0
#endif
#if FASTEXP
#define EXPF __expf
#else
#define EXPF expf
#endif
#define NLK ((BMC * KD / 4 + NT - 1) / NT)
// DBUF: double-buffered shared chunks (needs PREFETCH): one barrier per chunk instead of two
#ifndef DBUF
#define DBUF 0
#endif
#if DBUF && !PREFETCH
#error "DBUF needs PREFETCH"
#endif
#define NBUF (DBUF ? 2 : 1)
// LDSM: K and V fragments via ldmatrix (x4: 4 k-/n-steps per instruction); V staged row-major
// [slot][vdim] and read with ldmatrix.trans (no bank-conflicted transposed 2-byte stores)
#ifndef LDSM
#define LDSM 0
#endif
#define VSR (VD + 8)
#if LDSM && ((KD % 32) || (VD % 32))
#error "LDSM needs KD and VD multiples of 32 (ldmatrix x4 covers 4 8-wide steps)"
#endif
// SACC (SPLIT only): the hi*lo correction products of S accumulate in their own registers
// (two dependent MMA chains of KD/8 per tile instead of one of 3*KD/8), added in fp32 at the end
#ifndef SACC
#define SACC 0
#endif
#define SACC_ (SACC && SPLIT)
#define NLV ((BMC * VD / 4 + NT - 1) / NT)
#define KST (KD + 8)
#define VST (BMC + 8)

typedef unsigned int u32;
template <typename T> struct Vec4;
template <> struct Vec4<float> { typedef float4 type; };
template <> struct Vec4<__half> { typedef uint2 type; };
typedef Vec4<TIN>::type tin4;

__device__ __forceinline__ void unpack4(const float4 v, float* f) { f[0] = v.x; f[1] = v.y; f[2] = v.z; f[3] = v.w; }
__device__ __forceinline__ void unpack4(const uint2 v, float* f) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
  const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
  f[0] = a.x; f[1] = a.y; f[2] = c.x; f[3] = c.y;
}
__device__ __forceinline__ u32 pack2(float x, float y) {
  __half2 h = __floats2half2_rn(x, y);
  return *reinterpret_cast<u32*>(&h);
}
// x ~= hi + lo (both fp16)
__device__ __forceinline__ void split2(float x, float y, u32& hi, u32& lo) {
  __half2 h = __floats2half2_rn(x, y);
  const float2 f = __half22float2(h);
  hi = *reinterpret_cast<u32*>(&h);
  lo = pack2(x - f.x, y - f.y);
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 b0) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}
// One 64-bit shared store per thread (4 halves): a half-warp writes 128 contiguous bytes,
// conflict-free, where two 32-bit stores per thread were 2-way bank-conflicted (ncu, Devin job 13).
// The stored values are unchanged.
__device__ __forceinline__ void st64(__half* p, u32 a, u32 b) {
  uint2 v; v.x = a; v.y = b;
  *reinterpret_cast<uint2*>(p) = v;
}
__device__ __forceinline__ void ldsm4(u32* r, const __half* p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(u32* r, const __half* p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ float qmax(float x) {
  x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
  return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}
__device__ __forceinline__ float qsum(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 1);
  return x + __shfl_xor_sync(0xffffffffu, x, 2);
}

#ifndef MINB
#define MINB 1
#endif
extern "C" __global__ void __launch_bounds__(NT, MINB) nd_retr(
    const __half* __restrict__ q, const TIN* __restrict__ keys, const TIN* __restrict__ vals,
    const float* __restrict__ lmo, const float* __restrict__ lmn, const float* __restrict__ live,
    float* __restrict__ oo, float* __restrict__ izo, float* __restrict__ mn_out,
    float* __restrict__ ln_out, float* __restrict__ an_out, float* __restrict__ mx_out) {
  __shared__ __align__(16) __half Ks_[NBUF * BMC * KST];   // [buf][slot][dim]
#if LDSM
  __shared__ __align__(16) __half Vt_[NBUF * BMC * VSR];   // [buf][slot][vdim] (row-major)
#else
  __shared__ __align__(16) __half Vt_[NBUF * VD * VST];    // [buf][vdim][slot] (transposed)
#endif
#if SPLIT
  __shared__ __align__(16) __half Ksl_[NBUF * BMC * KST];
#if LDSM
  __shared__ __align__(16) __half Vtl_[NBUF * BMC * VSR];
#else
  __shared__ __align__(16) __half Vtl_[NBUF * VD * VST];
#endif
#endif
  __shared__ float lmo_[NBUF * BMC];
#if DUAL
  __shared__ float lmn_[NBUF * BMC];
#endif
#if MAXSIM
  __shared__ float live_[NBUF * BMC];
#endif
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;   // rows g and g+8 of this warp's 16
  const int tg = lane & 3;   // column pair 2tg, 2tg+1

  // Q as A fragments: k-step d covers dims 8d..8d+7
  u32 qa[KD / 8][2];
#if SPLIT
  u32 qla[KD / 8][2];
#endif
  {
    const __half* qw = q + (((size_t)b * gridDim.y + blockIdx.y) * QP + w * 16) * QLD;
#pragma unroll
    for (int d = 0; d < KD / 8; ++d) {
      qa[d][0] = *reinterpret_cast<const u32*>(qw + (size_t)g * QLD + 8 * d + 2 * tg);
      qa[d][1] = *reinterpret_cast<const u32*>(qw + (size_t)(g + 8) * QLD + 8 * d + 2 * tg);
#if SPLIT
      qla[d][0] = *reinterpret_cast<const u32*>(qw + (size_t)g * QLD + KD + 8 * d + 2 * tg);
      qla[d][1] = *reinterpret_cast<const u32*>(qw + (size_t)(g + 8) * QLD + KD + 8 * d + 2 * tg);
#endif
    }
  }
  float ao[VD / 8][4];
#pragma unroll
  for (int t = 0; t < VD / 8; ++t) ao[t][0] = ao[t][1] = ao[t][2] = ao[t][3] = 0.0f;
  float mo0 = NEG_INF, mo1 = NEG_INF, lo0 = 0.0f, lo1 = 0.0f;   // l: per-lane partial sums
#if DUAL
  float an[VD / 8][4];
#pragma unroll
  for (int t = 0; t < VD / 8; ++t) an[t][0] = an[t][1] = an[t][2] = an[t][3] = 0.0f;
  float mn0 = NEG_INF, mn1 = NEG_INF, ln0 = 0.0f, ln1 = 0.0f;
#endif
#if MAXSIM
  float mx0 = NEG_INF, mx1 = NEG_INF;
#endif

  const TIN* kb = keys + (size_t)b * MSLOTS * KD;
  const TIN* vb = vals + (size_t)b * MSLOTS * VD;
#if PREFETCH
  tin4 kreg[NLK], vreg[NLV];
#endif
  // global -> registers for chunk ms (PREFETCH only)
  auto fetch = [&](int ms) {
#if PREFETCH
#pragma unroll
    for (int i = 0; i < NLK; ++i) {
      const int e = 4 * (tid + i * NT);
      if (e < BMC * KD) kreg[i] = *reinterpret_cast<const tin4*>(kb + (size_t)ms * KD + e);
    }
#pragma unroll
    for (int i = 0; i < NLV; ++i) {
      const int e = 4 * (tid + i * NT);
      if (e < BMC * VD) vreg[i] = *reinterpret_cast<const tin4*>(vb + (size_t)ms * VD + e);
    }
#endif
  };
  // registers (PREFETCH) or global -> shared buffer BUF for chunk ms
  auto stage = [&](int ms, int BUF) {
    __half* Ks = Ks_ + BUF * (BMC * KST);
#if LDSM
    __half* Vt = Vt_ + BUF * (BMC * VSR);
#else
    __half* Vt = Vt_ + BUF * (VD * VST);
#endif
#if SPLIT
    __half* Ksl = Ksl_ + BUF * (BMC * KST);
#if LDSM
    __half* Vtl = Vtl_ + BUF * (BMC * VSR);
#else
    __half* Vtl = Vtl_ + BUF * (VD * VST);
#endif
#endif
    float* lmo_s = lmo_ + BUF * BMC;
#if DUAL
    float* lmn_s = lmn_ + BUF * BMC;
#endif
#if MAXSIM
    float* live_s = live_ + BUF * BMC;
#endif
#pragma unroll
    for (int i = 0; i < NLK; ++i) {
      const int e = 4 * (tid + i * NT);
      if (e < BMC * KD) {
        float f[4];
#if PREFETCH
        unpack4(kreg[i], f);
#else
        unpack4(*reinterpret_cast<const tin4*>(kb + (size_t)ms * KD + e), f);
#endif
        __half* dst = Ks + (e / KD) * KST + (e % KD);
#if SPLIT
        __half* dsl = Ksl + (e / KD) * KST + (e % KD);
        u32 h0, l0, h1, l1;
        split2(f[0], f[1], h0, l0);
        split2(f[2], f[3], h1, l1);
        st64(dst, h0, h1);
        st64(dsl, l0, l1);
#else
        st64(dst, pack2(f[0], f[1]), pack2(f[2], f[3]));
#endif
      }
    }
#pragma unroll
    for (int i = 0; i < NLV; ++i) {
      const int e = 4 * (tid + i * NT);
      if (e < BMC * VD) {
        float f[4];
#if PREFETCH
        unpack4(vreg[i], f);
#else
        unpack4(*reinterpret_cast<const tin4*>(vb + (size_t)ms * VD + e), f);
#endif
        const int slot = e / VD, c = e % VD;
#if LDSM
        __half* dv = Vt + slot * VSR + c;
#if SPLIT
        __half* dvl = Vtl + slot * VSR + c;
        u32 h0, l0, h1, l1;
        split2(f[0], f[1], h0, l0);
        split2(f[2], f[3], h1, l1);
        st64(dv, h0, h1);
        st64(dvl, l0, l1);
#else
        st64(dv, pack2(f[0], f[1]), pack2(f[2], f[3]));
#endif
#else
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const __half h = __float2half_rn(f[u]);
          Vt[(c + u) * VST + slot] = h;
#if SPLIT
          Vtl[(c + u) * VST + slot] = __float2half_rn(f[u] - __half2float(h));
#endif
        }
#endif
      }
    }
    for (int e = tid; e < BMC; e += NT) {
      lmo_s[e] = lmo[(size_t)b * MSLOTS + ms + e];
#if DUAL
      lmn_s[e] = lmn[(size_t)b * MSLOTS + ms + e];
#endif
#if MAXSIM
      live_s[e] = live[(size_t)b * MSLOTS + ms + e];
#endif
    }
  };
  // one chunk of S, online softmax and P V on shared buffer BUF
  auto compute = [&](int BUF) {
    __half* Ks = Ks_ + BUF * (BMC * KST);
#if LDSM
    __half* Vt = Vt_ + BUF * (BMC * VSR);
#else
    __half* Vt = Vt_ + BUF * (VD * VST);
#endif
#if SPLIT
    __half* Ksl = Ksl_ + BUF * (BMC * KST);
#if LDSM
    __half* Vtl = Vtl_ + BUF * (BMC * VSR);
#else
    __half* Vtl = Vtl_ + BUF * (VD * VST);
#endif
#endif
    float* lmo_s = lmo_ + BUF * BMC;
#if DUAL
    float* lmn_s = lmn_ + BUF * BMC;
#endif
#if MAXSIM
    float* live_s = live_ + BUF * BMC;
#endif

    // S = Q K^T: tile j covers slots 8j..8j+7; s[j][0..1] row g, s[j][2..3] row g+8, cols 2tg, 2tg+1
    float s[BMC / 8][4];
#if SACC_
    float sl[BMC / 8][4];
#define SLO sl[j]
#else
#define SLO s[j]
#endif
#pragma unroll
    for (int j = 0; j < BMC / 8; ++j) {
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
#if SACC_
      sl[j][0] = sl[j][1] = sl[j][2] = sl[j][3] = 0.0f;
#endif
#if LDSM
      // ldmatrix x4: lanes 8m..8m+7 address rows (slots 8j..8j+7) of the 8x8 block at dims 8(4d4+m)
#pragma unroll
      for (int d4 = 0; d4 < KD / 32; ++d4) {
        u32 kf[4];
        ldsm4(kf, Ks + (8 * j + (lane & 7)) * KST + 8 * (4 * d4 + (lane >> 3)));
#if SPLIT
        u32 kl[4];
        ldsm4(kl, Ksl + (8 * j + (lane & 7)) * KST + 8 * (4 * d4 + (lane >> 3)));
#endif
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int d = 4 * d4 + m;
          mma16816(s[j], qa[d][0], qa[d][1], kf[m]);
#if SPLIT
          mma16816(SLO, qla[d][0], qla[d][1], kf[m]);
          mma16816(SLO, qa[d][0], qa[d][1], kl[m]);
#endif
        }
      }
#else
#pragma unroll
      for (int d = 0; d < KD / 8; ++d) {
        const u32 kf = *reinterpret_cast<const u32*>(Ks + (8 * j + g) * KST + 8 * d + 2 * tg);
        mma16816(s[j], qa[d][0], qa[d][1], kf);
#if SPLIT
        mma16816(SLO, qla[d][0], qla[d][1], kf);
        const u32 kl = *reinterpret_cast<const u32*>(Ksl + (8 * j + g) * KST + 8 * d + 2 * tg);
        mma16816(SLO, qa[d][0], qa[d][1], kl);
#endif
      }
#endif
#if SACC_
      s[j][0] += sl[j][0]; s[j][1] += sl[j][1]; s[j][2] += sl[j][2]; s[j][3] += sl[j][3];
#endif
    }

#undef SLO
    // online softmax in registers
    float co0 = NEG_INF, co1 = NEG_INF;
#if DUAL
    float cn0 = NEG_INF, cn1 = NEG_INF;
#endif
#pragma unroll
    for (int j = 0; j < BMC / 8; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int c = 8 * j + 2 * tg + h;
        const float lo_ = lmo_s[c];
        co0 = fmaxf(co0, s[j][h] + lo_);
        co1 = fmaxf(co1, s[j][2 + h] + lo_);
#if DUAL
        const float ln_ = lmn_s[c];
        cn0 = fmaxf(cn0, s[j][h] + ln_);
        cn1 = fmaxf(cn1, s[j][2 + h] + ln_);
#endif
#if MAXSIM
        if (live_s[c] > 0.0f) {
          mx0 = fmaxf(mx0, s[j][h]);
          mx1 = fmaxf(mx1, s[j][2 + h]);
        }
#endif
      }
    }
    const float nmo0 = fmaxf(mo0, qmax(co0)), nmo1 = fmaxf(mo1, qmax(co1));
    const float ro0 = EXPF(mo0 - nmo0), ro1 = EXPF(mo1 - nmo1);
    mo0 = nmo0; mo1 = nmo1;
    lo0 *= ro0; lo1 *= ro1;
#pragma unroll
    for (int t = 0; t < VD / 8; ++t) { ao[t][0] *= ro0; ao[t][1] *= ro0; ao[t][2] *= ro1; ao[t][3] *= ro1; }
#if DUAL
    const float nmn0 = fmaxf(mn0, qmax(cn0)), nmn1 = fmaxf(mn1, qmax(cn1));
    const float rn0 = EXPF(mn0 - nmn0), rn1 = EXPF(mn1 - nmn1);
    mn0 = nmn0; mn1 = nmn1;
    ln0 *= rn0; ln1 *= rn1;
#pragma unroll
    for (int t = 0; t < VD / 8; ++t) { an[t][0] *= rn0; an[t][1] *= rn0; an[t][2] *= rn1; an[t][3] *= rn1; }
#endif

    // O += P V, one 8-slot k-step per S tile; P goes straight from the S registers
#pragma unroll
    for (int j = 0; j < BMC / 8; ++j) {
      const int c = 8 * j + 2 * tg;
      const float l0 = lmo_s[c], l1 = lmo_s[c + 1];
      const float p00 = EXPF(s[j][0] + l0 - mo0), p01 = EXPF(s[j][1] + l1 - mo0);
      const float p10 = EXPF(s[j][2] + l0 - mo1), p11 = EXPF(s[j][3] + l1 - mo1);
      lo0 += p00 + p01; lo1 += p10 + p11;
#if SPLIT
      u32 pa0, pa1, pl0, pl1;
      split2(p00 * PSCALE, p01 * PSCALE, pa0, pl0);
      split2(p10 * PSCALE, p11 * PSCALE, pa1, pl1);
#else
      const u32 pa0 = pack2(p00, p01), pa1 = pack2(p10, p11);
#endif
#if DUAL
      const float k0 = lmn_s[c], k1 = lmn_s[c + 1];
      const float q00 = EXPF(s[j][0] + k0 - mn0), q01 = EXPF(s[j][1] + k1 - mn0);
      const float q10 = EXPF(s[j][2] + k0 - mn1), q11 = EXPF(s[j][3] + k1 - mn1);
      ln0 += q00 + q01; ln1 += q10 + q11;
#if SPLIT
      u32 na0, na1, nl0, nl1;
      split2(q00 * PSCALE, q01 * PSCALE, na0, nl0);
      split2(q10 * PSCALE, q11 * PSCALE, na1, nl1);
#else
      const u32 na0 = pack2(q00, q01), na1 = pack2(q10, q11);
#endif
#endif
#if LDSM
      // ldmatrix x4 .trans: lanes 8m..8m+7 address rows (slots 8j..8j+7) of the row-major V block
      // at vdims 8(4t4+m); each lane receives V[8j+2tg..+1][8t+g], the m16n8k8 B fragment
      u32 vfs[VD / 8];
#if SPLIT
      u32 vls[VD / 8];
#endif
#pragma unroll
      for (int t4 = 0; t4 < VD / 32; ++t4) {
        ldsm4t(vfs + 4 * t4, Vt + (8 * j + (lane & 7)) * VSR + 8 * (4 * t4 + (lane >> 3)));
#if SPLIT
        ldsm4t(vls + 4 * t4, Vtl + (8 * j + (lane & 7)) * VSR + 8 * (4 * t4 + (lane >> 3)));
#endif
      }
#endif
#pragma unroll
      for (int t = 0; t < VD / 8; ++t) {
#if LDSM
        const u32 vf = vfs[t];
#else
        const u32 vf = *reinterpret_cast<const u32*>(Vt + (8 * t + g) * VST + 8 * j + 2 * tg);
#endif
        mma16816(ao[t], pa0, pa1, vf);
#if DUAL
        mma16816(an[t], na0, na1, vf);
#endif
#if SPLIT
        mma16816(ao[t], pl0, pl1, vf);
#if LDSM
        const u32 vl = vls[t];
#else
        const u32 vl = *reinterpret_cast<const u32*>(Vtl + (8 * t + g) * VST + 8 * j + 2 * tg);
#endif
        mma16816(ao[t], pa0, pa1, vl);
#if DUAL
        mma16816(an[t], nl0, nl1, vf);
        mma16816(an[t], na0, na1, vl);
#endif
#endif
      }
    }
  };
#if DBUF
  fetch(0);
  stage(0, 0);
  if (BMC < MSLOTS) fetch(BMC);
  __syncthreads();
  for (int m0 = 0; m0 < MSLOTS; m0 += BMC) {
    const int cur = (m0 / BMC) & 1;
    compute(cur);
    if (m0 + BMC < MSLOTS) {
      stage(m0 + BMC, cur ^ 1);   // buffer cur^1 was last read before the previous barrier
      if (m0 + 2 * BMC < MSLOTS) fetch(m0 + 2 * BMC);
    }
    __syncthreads();
  }
#else
  fetch(0);
  for (int m0 = 0; m0 < MSLOTS; m0 += BMC) {
    __syncthreads();  // previous chunk fully consumed
    stage(m0, 0);
    if (m0 + BMC < MSLOTS) fetch(m0 + BMC);
    __syncthreads();
    compute(0);
  }
#endif

  // epilogue
  lo0 = qsum(lo0); lo1 = qsum(lo1);
  const float io0 = 1.0f / lo0, io1 = 1.0f / lo1;
#if SPLIT
  const float so0 = io0 * (1.0f / PSCALE), so1 = io1 * (1.0f / PSCALE);
#else
  const float so0 = io0, so1 = io1;
#endif
  const size_t r0 = ((size_t)b * gridDim.y + blockIdx.y) * QP + w * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int t = 0; t < VD / 8; ++t) {
    *reinterpret_cast<float2*>(oo + r0 * VD + 8 * t + 2 * tg) = make_float2(ao[t][0] * so0, ao[t][1] * so0);
    *reinterpret_cast<float2*>(oo + r1 * VD + 8 * t + 2 * tg) = make_float2(ao[t][2] * so1, ao[t][3] * so1);
  }
#if DUAL
  ln0 = qsum(ln0); ln1 = qsum(ln1);
#if SPLIT
  const float sn = 1.0f / PSCALE;
#else
  const float sn = 1.0f;
#endif
#pragma unroll
  for (int t = 0; t < VD / 8; ++t) {
    *reinterpret_cast<float2*>(an_out + r0 * VD + 8 * t + 2 * tg) = make_float2(an[t][0] * sn, an[t][1] * sn);
    *reinterpret_cast<float2*>(an_out + r1 * VD + 8 * t + 2 * tg) = make_float2(an[t][2] * sn, an[t][3] * sn);
  }
#endif
#if MAXSIM
  mx0 = qmax(mx0); mx1 = qmax(mx1);
#endif
  if (tg == 0) {
    izo[r0] = io0; izo[r1] = io1;
#if DUAL
    mn_out[r0] = mn0; mn_out[r1] = mn1;
    ln_out[r0] = ln0; ln_out[r1] = ln1;
#endif
#if MAXSIM
    mx_out[r0] = mx0; mx_out[r1] = mx1;
#endif
  }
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
def compile_ptx(kd, vd, nw, bmc, mslots, dual, maxsim, tin, arch=75, split=False, vec4=True, prefetch=True,
                impl="wmma", minb=1, fastexp=False, dbuf=False, ldsm=False, sacc=False):
  """CUDA source -> PTX text (NVRTC), with the .version line lowered to _PTX_VERSION."""
  lib = _nvrtc()
  if lib is None:
    raise RuntimeError("NVRTC not found: pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12")
  prog = ctypes.c_void_p()
  src = (CUDA_SRC_MMA if impl == "mma" else CUDA_SRC).encode()
  rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src, b"nd_retr.cu", 0, None, None)
  if rc != 0:
    raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
  opts = [f"--gpu-architecture=compute_{arch}", "--std=c++17", "-default-device",
          f"-DKD={kd}", f"-DVD={vd}", f"-DNW={nw}", f"-DBMC={bmc}", f"-DMSLOTS={mslots}",
          f"-DDUAL={int(dual)}", f"-DMAXSIM={int(maxsim)}", f"-DTIN={tin}",
          f"-DVEC4={int(vec4)}", f"-DSPLIT={int(split)}", f"-DPREFETCH={int(prefetch)}", f"-DMINB={int(minb)}", f"-DFASTEXP={int(fastexp)}", f"-DDBUF={int(dbuf and prefetch)}",
          f"-DLDSM={int(ldsm)}", f"-DSACC={int(sacc)}"]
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
                    cfg.get("prefetch", True), cfg.get("impl", "wmma"), cfg.get("minb", 1),
                    cfg.get("fastexp", False), cfg.get("dbuf", False), cfg.get("ldsm", False),
                    cfg.get("sacc", False))
  kernel = gt.TritonKernel("nd_retr", cfg["nw"], 1, 0, ptx, "", cfg["arch"])
  params = [gt.create_array_parameter(0, 16) for _ in range(len(ctx.avals_in) + len(ctx.avals_out))]
  call = gt.TritonKernelCall(kernel, b, cfg.get("tiles", 1), 1, params)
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
  M % bmc == 0.  Returns (oo (B,Q,V), izo (B,Q), mn, ln, an, mx) with Q padded to tiles*16*nw
  (callers slice); mn/ln/an only meaningful when lm_new is given, mx when live is."""
  b, nq, kd = q.shape
  m, vd = keys.shape[1], vals.shape[-1]
  # Query rows per block: 16 * nw (one warp per 16).  Larger Q is tiled over gridDim.y
  # (each tile re-reads the instance's K/V); the outputs are (B, tiles * qp, ...).
  nw = min(-(-nq // 16), int(os.environ.get("ND_RETR_WMMA_MAXW", "5")))
  tiles = -(-nq // (16 * nw))
  qp = 16 * nw * tiles
  if split:  # fp32 operands as fp16 hi+lo pairs (near-fp32 accuracy on tensor cores)
    # hi = q with the low 13 mantissa bits cleared (exact in fp16), lo = q - hi.  Not written
    # as q - f32(f16(q)): XLA's GPU pipeline folds that convert round trip to 0 under
    # excess precision (T4 job 7: the lo half vanished, fp16-level error).
    q32 = q.astype(jnp.float32)
    hi32 = jax.lax.bitcast_convert_type(
        jax.lax.bitcast_convert_type(q32, jnp.uint32) & jnp.uint32(0xFFFFE000), jnp.float32)
    qh = jnp.concatenate([hi32.astype(jnp.float16), (q32 - hi32).astype(jnp.float16)], axis=-1)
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
  impl = os.environ.get("ND_RETR_WMMA_IMPL", "mma")
  maxsim = live is not None
  lmo = lm_old.astype(jnp.float32)
  lmn = lm_new.astype(jnp.float32) if dual else lmo
  lv = live.astype(jnp.float32) if maxsim else lmo
  # Per-kind defaults (an empty env value means the default).  T4 jobs 14 and 17 (B=1152 Q=80
  # M=1024, i.e. 5 warps/block; errors unchanged or lower):
  # - LDSM (ldmatrix fragments, row-major V: conflict-free staging) is never slower and gives
  #   identical errors; on by default wherever it applies (mma, KD and VD multiples of 32).
  # - SACC (split S correction products in their own accumulator): the fastest split dual
  #   (7.02 ms, 4.66x XLA; LDSM alone 8.31) and more accurate (max err 1.75e-5 vs 2.15e-5).
  # - MINB: split dual 2 (job 9).  With LDSM at 5 warps: MINB3 for split single (3.44 ms, 5.05x;
  #   128 regs, no spill) and for fp16 single and dual with prefetch off (dual 4.40 ms, 6.65x
  #   vs 10.65 at MINB1; prefetch on spills 88 B at MINB3).  Fewer warps (discovery's Q=32 is
  #   2 warps/block) keep MINB1 and prefetch: there MINB does not cap registers, and that read
  #   is DRAM-bound (about 600 MB per fp32 call).
  ldsm = (impl == "mma" and kd % 32 == 0 and vd % 32 == 0
          and (os.environ.get("ND_RETR_WMMA_LDSM", "") or "1") == "1")
  sacc = impl == "mma" and bool(split) and (os.environ.get("ND_RETR_WMMA_SACC", "") or "1") == "1"
  minb = int(os.environ.get("ND_RETR_WMMA_MINB", "")
             or ("2" if (dual and split and impl == "mma") else
                 "3" if (impl == "mma" and ldsm and nw >= 5) else "1"))
  prefetch = (os.environ.get("ND_RETR_WMMA_PREFETCH", "")
              or ("0" if ((dual and impl == "wmma") or (impl == "mma" and not split and minb >= 3)) else "1")) == "1"
  cfg = (("kd", kd), ("vd", vd), ("nw", nw), ("bmc", bmc), ("m", m), ("dual", dual), ("maxsim", maxsim),
         ("tin", tin), ("arch", _arch()), ("qp", qp), ("tiles", tiles), ("split", bool(split)),
         ("vec4", os.environ.get("ND_RETR_WMMA_VEC4", "1") == "1"),
         # T4 (job 7, B=1152 Q=80 M=1024): the mma kernel wins every kind (dual 4.92 ms vs
         # wmma 5.78 ms vs XLA 29.7 ms; single 2.65 vs 2.84 vs 13.7 ms), with prefetch on at BMC16.
         # The wmma kernel keeps prefetch off for dual reads (5.77 vs 7.63 ms).
         ("prefetch", prefetch),
         ("impl", impl),
         ("minb", minb),  # __launch_bounds__ min blocks/SM (mma kernel)
         ("fastexp", os.environ.get("ND_RETR_WMMA_FASTEXP", "0") == "1"),
         ("dbuf", os.environ.get("ND_RETR_WMMA_DBUF", "0") == "1"),
         ("ldsm", ldsm), ("sacc", sacc))
  return tuple(_call(cfg)(qh, keys, vals, lmo, lmn, lv))
