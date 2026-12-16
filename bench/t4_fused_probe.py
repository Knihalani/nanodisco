"""Microbenchmark: fused retrieval kernels vs the XLA reads, on the GPU.

Discovery shape per call: B memory instances x Q=T*A queries x M=1024 slots, K=V=64.
Backends (ND_RETR_FUSED_BACKEND): pallas (sm80+), triton (jax-triton; FMA dots below
sm80), wmma (hand-written tensor-core CUDA via NVRTC; fp16 reads, and fp32 reads as fp16 hi/lo
splits, sm70+).
Prints one FUSED line per (kind, half, backend, config):
  FUSED {"kind": single|proj28|dual, "half": ..., "backend": ..., "cfg": ..., "ms": ..., "ref_ms": ...,
         "speedup": ..., "max_err...": ...}
Run on the GPU:  python bench/t4_fused_probe.py [--b 1152] [--backends triton,wmma]
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax
import jax.numpy as jnp

from nanodisco.fused_retrieval import fused_dual_read, fused_softmax_read, merge_written, reference_softmax_read

def _w(impl, bmc, prefetch, split=0, minb=1, fastexp=0, dbuf=0, ldsm=0, sacc=0):
  """wmma-backend config: every knob set explicitly (os.environ persists across configs).
  minb="" leaves the launch bound at run()'s per-kind default."""
  return ({"ND_RETR_WMMA_IMPL": impl, "ND_RETR_WMMA_BMC": str(bmc), "ND_RETR_WMMA_PREFETCH": str(prefetch),
           "ND_RETR_WMMA_SPLIT": str(split), "ND_RETR_WMMA_MINB": str(minb),
           "ND_RETR_WMMA_FASTEXP": str(fastexp), "ND_RETR_WMMA_DBUF": str(dbuf),
           "ND_RETR_WMMA_LDSM": str(ldsm), "ND_RETR_WMMA_SACC": str(sacc)}, None)


def _d(split):
  """The shipped per-kind defaults: every tunable knob empty (= its default)."""
  return ({"ND_RETR_WMMA_IMPL": "mma", "ND_RETR_WMMA_BMC": "16", "ND_RETR_WMMA_PREFETCH": "",
           "ND_RETR_WMMA_SPLIT": str(split), "ND_RETR_WMMA_MINB": "", "ND_RETR_WMMA_FASTEXP": "0",
           "ND_RETR_WMMA_DBUF": "0", "ND_RETR_WMMA_LDSM": "", "ND_RETR_WMMA_SACC": ""}, None)


# backend -> half -> list of (env overrides, triton tcfg)
CONFIGS = {
    "pallas": {None: [({}, None)], "fp16": [({}, None)]},
    "triton": {None: [({}, (16, 4, 1)), ({}, (16, 8, 1)), ({}, (32, 4, 1))],
               "fp16": [({}, (32, 4, 1)), ({}, (32, 8, 1)), ({}, (16, 4, 1))]},
    # fp32 via hi/lo split.  ptxas sm_75 (5 warps): single 153 regs (MINB3 -> 128, no spill: 3 blocks/SM),
    # dual 202 regs = 1 block/SM (MINB2 -> 168, 24 B spill; MINB3 -> 128, 160 B spill)
    # LDSM (ldmatrix fragments, V row-major): split single 139 regs, dual 213 (MINB2 -> 168)
    "wmma": {None: [_d(1), _w("mma", 16, 1, split=1, minb=""), _w("mma", 16, 0, split=1, minb=""),
                    _w("mma", 16, 0, split=1, minb="", ldsm=1, sacc=1), _w("mma", 16, 1, split=1, minb=1),
                    _w("mma", 16, 1, split=1, minb=3), _w("mma", 16, 1, split=1, minb=3, fastexp=1),
                    _w("mma", 16, 1, split=1, minb=2, dbuf=1), _w("mma", 16, 1, split=1, minb="", ldsm=1),
                    _w("mma", 16, 1, split=1, minb=3, ldsm=1), _w("mma", 16, 1, split=1, minb=2, ldsm=1, dbuf=1),
                    _w("mma", 16, 1, split=1, minb="", ldsm=1, sacc=1), _w("mma", 16, 1, split=1, minb="", sacc=1)],
             "fp16": [_d(0), _w("mma", 16, 0, minb=3, ldsm=1), _w("mma", 16, 1, minb=2, ldsm=1), _w("mma", 16, 0, minb=2, ldsm=1),
                      _w("mma", 16, 1, ldsm=1), _w("mma", 16, 1, minb=3, ldsm=1), _w("mma", 32, 1, ldsm=1),
                      _w("mma", 16, 1), _w("mma", 16, 1, minb=3), _w("mma", 16, 1, minb=4), _w("mma", 16, 1, fastexp=1),
                      _w("mma", 16, 1, minb=3, fastexp=1), _w("mma", 16, 1, dbuf=1), _w("mma", 16, 1, dbuf=1, fastexp=1),
                      _w("mma", 32, 1, dbuf=1), _w("mma", 16, 0), _w("mma", 8, 1), _w("wmma", 16, 0)]},
}


def bench(fn, *args, reps=20):
  out = fn(*args)
  jax.block_until_ready(out)
  t0 = time.perf_counter()
  for _ in range(reps):
    out = fn(*args)
  jax.block_until_ready(out)
  return (time.perf_counter() - t0) / reps * 1e3, out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--b", type=int, default=1152)
  ap.add_argument("--q", type=int, default=80)
  ap.add_argument("--m", type=int, default=1024)
  ap.add_argument("--reps", type=int, default=20)
  ap.add_argument("--backends", default="triton,wmma")
  ap.add_argument("--halves", default="fp32,fp16", help="comma list of fp32 / fp16")
  args = ap.parse_args()
  dev = jax.devices()[0]
  print("DEVICE", dev.device_kind, jax.default_backend(), getattr(dev, "compute_capability", None), flush=True)
  try:
    import jax_triton, triton
    print("TRITON", triton.__version__, flush=True)
  except Exception as e:
    print("TRITON missing:", e, flush=True)
  try:
    from nanodisco import fused_retrieval_cuda as fc
    print("WMMA available", fc.available(), fc._include_dirs(), flush=True)
  except Exception as e:
    print("WMMA import failed:", e, flush=True)

  ks = jax.random.split(jax.random.PRNGKey(0), 5)
  b, nq, m = args.b, args.q, args.m
  q = jax.random.normal(ks[0], (b, nq, 64)) * 3.0
  keys = jax.random.normal(ks[1], (b, m, 64)) / 8.0
  lm = jnp.log(jax.random.uniform(ks[2], (b, m)) + 1e-6)
  v1 = jax.random.normal(ks[3], (b, m, 64))
  v2 = jax.random.normal(ks[4], (b, m, 28))
  t = 20
  pos = (jnp.arange(t)[None, :] + jax.random.randint(ks[0], (b, 1), 0, m)) % m
  bi = jnp.arange(b)[:, None]
  wk = jax.random.normal(ks[1], (b, t, 64)) / 8.0
  wv = jax.random.normal(ks[2], (b, t, 64))
  wm = jax.random.uniform(ks[3], (b, t))
  dm = 0.9 * jnp.exp(lm)
  live = jax.random.uniform(ks[4], (b, m)) > 0.3
  # Q tiling check (Q=200 -> 3 grid-y tiles of 80 rows in the CUDA kernels)
  bt = max(1, b // 4)
  q_t = jax.random.normal(ks[4], (bt, 200, 64)) * 3.0
  k_t, lm_t, v_t = keys[:bt], lm[:bt], v1[:bt]

  def mm(eq, a, c, hdt):
    if hdt is None:
      return jnp.einsum(eq, a, c)
    return jnp.einsum(eq, a.astype(hdt), c.astype(hdt), preferred_element_type=jnp.float32)

  def xla_shared(q, keys, v1, lm, wk, wv, wm, half):
    # the rule's XLA shared-QK path: one similarity GEMM, column patch, two reads, novelty max
    hdt = {None: None, "fp16": jnp.float16}[half]
    sim = mm("bqk,bmk->bqm", q, keys, hdt)
    def read(sim, lmass, v):
      sc = sim + lmass[:, None, :]
      e = jnp.exp(sc - jnp.max(sc, -1, keepdims=True))
      z = jnp.sum(e, -1, keepdims=True)
      return mm("bqm,bmv->bqv", e, v, hdt) / z, 1.0 / z
    ro, zo = read(sim, lm, v1)
    mx = jnp.max(jnp.where(live[:, None, :], sim[:, :t], -jnp.inf), -1)
    sim_n = sim.at[bi, :, pos].set(jnp.transpose(mm("bqk,btk->bqt", q, wk, hdt), (0, 2, 1)))
    nv = v1.at[bi, pos].set(wv)
    nm = dm.at[bi, pos].set(wm)
    rn, zn = read(sim_n, jnp.log(nm + 1e-6), nv)
    return ro, zo, rn, zn, mx

  def dual(q, keys, v1, lm, wk, wv, wm, half, tcfg):
    hdt = {None: None, "fp16": jnp.float16}[half]
    written = jnp.zeros((b, m), bool).at[bi, pos].set(True)
    ro, zo, st, mx = fused_dual_read(q, keys, v1, lm, jnp.log(dm + 1e-6), written, live=live, half=half, tcfg=tcfg)
    rn, zn = merge_written(st, mm("bqk,btk->bqt", q, wk, hdt), jnp.log(wm + 1e-6), wv, half)
    return ro, zo, rn, zn, mx[:, :t]

  backends = args.backends.split(",")
  halves = [{"fp32": None, "fp16": "fp16"}[h] for h in args.halves.split(",")]
  for half in halves:
    refs = {}
    for kind, vals in (("single", (v1,)), ("proj28", (v2,))):
      fn = jax.jit(lambda q, k, l, *v, half=half: reference_softmax_read(q, k, l, v, half))
      refs[kind] = bench(fn, q, keys, lm, *vals, reps=args.reps)
    fn = jax.jit(lambda *a, half=half: xla_shared(*a, half))
    refs["dual"] = bench(fn, q, keys, v1, lm, wk, wv, wm, reps=args.reps)
    fn = jax.jit(lambda q, k, l, *v, half=half: reference_softmax_read(q, k, l, v, half))
    refs["tiled_q200"] = bench(fn, q_t, k_t, lm_t, v_t, reps=args.reps)
    for be in backends:
      for env, tcfg in CONFIGS.get(be, {}).get(half, []):
        os.environ["ND_RETR_FUSED_BACKEND"] = be
        os.environ.update(env)
        for kind in ("single", "proj28", "dual") + (("tiled_q200",) if be == "wmma" else ()):
          ref_ms, r = refs[kind]
          rec = {"kind": kind, "half": half, "backend": be, "cfg": env or tcfg, "b": b, "q": nq, "m": m,
                 "ref_ms": round(ref_ms, 3)}
          try:
            jax.clear_caches()
            if kind == "dual":
              f = jax.jit(lambda *a, half=half, tcfg=tcfg: dual(*a, half, tcfg))
              ms, o = bench(f, q, keys, v1, lm, wk, wv, wm, reps=args.reps)
              rec.update(max_err_old=float(jnp.max(jnp.abs(o[0] - r[0]))),
                         max_err_new=float(jnp.max(jnp.abs(o[2] - r[2]))),
                         invz_rel_err=float(jnp.max(jnp.abs(o[1] / r[1] - 1))),
                         maxsim_err=float(jnp.max(jnp.abs(o[4] - r[4]))))
            elif kind == "tiled_q200":
              f = jax.jit(lambda q, k, l, *v, half=half, tcfg=tcfg: fused_softmax_read(q, k, l, v, half=half, tcfg=tcfg))
              ms, o = bench(f, q_t, k_t, lm_t, v_t, reps=args.reps)
              rec.update(b=bt, q=200, max_err=float(jnp.max(jnp.abs(o[0][0] - r[0][0]))),
                         invz_rel_err=float(jnp.max(jnp.abs(o[1] / r[1] - 1))))
            else:
              vals = (v1,) if kind == "single" else (v2,)
              f = jax.jit(lambda q, k, l, *v, half=half, tcfg=tcfg: fused_softmax_read(q, k, l, v, half=half, tcfg=tcfg))
              ms, o = bench(f, q, keys, lm, *vals, reps=args.reps)
              rec.update(max_err=float(jnp.max(jnp.abs(o[0][0] - r[0][0]))),
                         invz_rel_err=float(jnp.max(jnp.abs(o[1] / r[1] - 1))))
            rec.update(ms=round(ms, 3), speedup=round(ref_ms / ms, 2))
          except Exception as e:  # report and continue
            rec.update(error=f"{type(e).__name__}: {str(e)[:600]}")
          print("FUSED", json.dumps(rec), flush=True)
        for k in env:
          os.environ.pop(k, None)
  os.environ.pop("ND_RETR_FUSED_BACKEND", None)


if __name__ == "__main__":
  main()
