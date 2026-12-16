"""Microbenchmark: fused Pallas retrieval (nanodisco/fused_retrieval.py) vs the XLA read.

Discovery shape per call: B memory instances x Q=T*A queries x M=1024 slots, K=V=64
(plus the 28-wide projection table of PROJ_READ).  Prints one FUSED line per config:
  FUSED {"mode": ..., "half": ..., "block_m": ..., "warps": ..., "ms": ..., "ref_ms": ..., "speedup": ..., "max_err": ...}
Run on the GPU:  python bench/t4_fused_probe.py [--b 1152]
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


def bench(fn, *args, reps=20):
  out = fn(*args)
  jax.block_until_ready(out)
  t0 = time.perf_counter()
  for _ in range(reps):
    out = fn(*args)
  jax.block_until_ready(out)
  return (time.perf_counter() - t0) / reps * 1e3, out


# (pallas block_m, pallas warps, triton (block_m, warps, stages)); on sm75 the triton
# backend is used (auto) and the triton config applies, on sm80+ the pallas one.
CONFIGS = {None: [(64, 4, (16, 4, 1)), (128, 4, (16, 8, 1)), (64, 8, (32, 4, 1)), (128, 8, (32, 8, 1))],
           "fp16": [(64, 4, (32, 4, 1)), (128, 4, (32, 8, 1)), (64, 8, (16, 4, 1)), (128, 8, (64, 8, 1))]}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--b", type=int, default=1152)
  ap.add_argument("--q", type=int, default=80)
  ap.add_argument("--m", type=int, default=1024)
  ap.add_argument("--reps", type=int, default=20)
  args = ap.parse_args()
  print("DEVICE", jax.devices()[0].device_kind, jax.default_backend(),
        getattr(jax.devices()[0], "compute_capability", None), flush=True)
  try:
    import jax_triton, triton
    print("TRITON", triton.__version__, "jax_triton", getattr(jax_triton, "__version__", "?"), flush=True)
  except Exception as e:
    print("TRITON missing:", e, flush=True)
  ks = jax.random.split(jax.random.PRNGKey(0), 5)
  b, nq, m = args.b, args.q, args.m
  q = jax.random.normal(ks[0], (b, nq, 64)) * 3.0
  keys = jax.random.normal(ks[1], (b, m, 64)) / 8.0
  lm = jnp.log(jax.random.uniform(ks[2], (b, m)) + 1e-6)
  v1 = jax.random.normal(ks[3], (b, m, 64))
  v2 = jax.random.normal(ks[4], (b, m, 28))
  for vals_name, vals in (("v64", (v1,)), ("proj28", (v2,))):
    for half in (None, "fp16"):
      ref = jax.jit(lambda q, k, l, *v, half=half: reference_softmax_read(q, k, l, v, half))
      ref_ms, (r_out, r_iz) = bench(ref, q, keys, lm, *vals, reps=args.reps)
      for bm, nw, tcfg in CONFIGS[half]:
          rec = {"vals": vals_name, "tcfg": tcfg, "half": half, "block_m": bm, "warps": nw, "b": b, "q": nq, "m": m,
                 "ref_ms": round(ref_ms, 3)}
          try:
            f = lambda q, k, l, *v, half=half, bm=bm, nw=nw, tcfg=tcfg: fused_softmax_read(
                q, k, l, v, half=half, block_m=bm, num_warps=nw, tcfg=tcfg)
            ms, (f_out, f_iz) = bench(f, q, keys, lm, *vals, reps=args.reps)
            err = max(float(jnp.max(jnp.abs(a - c))) for a, c in zip(r_out, f_out))
            zerr = float(jnp.max(jnp.abs(r_iz - f_iz) / r_iz))
            rec.update(ms=round(ms, 3), speedup=round(ref_ms / ms, 2), max_err=err, invz_rel_err=zerr)
          except Exception as e:  # report and continue
            rec.update(error=f"{type(e).__name__}: {str(e)[:400]}")
          print("FUSED", json.dumps(rec), flush=True)
  # dual: pre-write read + post-write read (T rows written), as the rule does per step.
  t = 20
  pos = (jnp.arange(t)[None, :] + jax.random.randint(ks[0], (b, 1), 0, m)) % m
  bi = jnp.arange(b)[:, None]
  wk = jax.random.normal(ks[1], (b, t, 64)) / 8.0
  wv = jax.random.normal(ks[2], (b, t, 64))
  wm = jax.random.uniform(ks[3], (b, t))
  mass = jnp.exp(lm)
  dm = 0.9 * mass

  def xla_shared(q, keys, v1, lm, wk, wv, wm, half):
    # the rule's XLA shared-QK path: one similarity GEMM, column patch, two reads
    hdt = {None: None, "fp16": jnp.float16}[half]
    def mm(eq, a, c):
      if hdt is None:
        return jnp.einsum(eq, a, c)
      return jnp.einsum(eq, a.astype(hdt), c.astype(hdt), preferred_element_type=jnp.float32)
    sim = mm("bqk,bmk->bqm", q, keys)
    def read(sim, lmass, v):
      sc = sim + lmass[:, None, :]
      e = jnp.exp(sc - jnp.max(sc, -1, keepdims=True))
      z = jnp.sum(e, -1, keepdims=True)
      return mm("bqm,bmv->bqv", e, v) / z, 1.0 / z
    ro, zo = read(sim, lm, v1)
    sim_n = sim.at[bi, :, pos].set(jnp.transpose(mm("bqk,btk->bqt", q, wk), (0, 2, 1)))
    nv = v1.at[bi, pos].set(wv)
    nm = dm.at[bi, pos].set(wm)
    rn, zn = read(sim_n, jnp.log(nm + 1e-6), nv)
    return ro, zo, rn, zn

  def dual(q, keys, v1, lm, wk, wv, wm, half, bm, nw, tcfg):
    written = jnp.zeros((b, m), bool).at[bi, pos].set(True)
    ro, zo, st = fused_dual_read(q, keys, v1, lm, jnp.log(dm + 1e-6), written, half=half, block_m=bm,
                                 num_warps=nw, tcfg=tcfg)
    hdt = {None: None, "fp16": jnp.float16}[half]
    sw = (jnp.einsum("bqk,btk->bqt", q, wk) if hdt is None else
          jnp.einsum("bqk,btk->bqt", q.astype(hdt), wk.astype(hdt), preferred_element_type=jnp.float32))
    rn, zn = merge_written(st, sw, jnp.log(wm + 1e-6), wv, half)
    return ro, zo, rn, zn

  for half in (None, "fp16"):
    ref = jax.jit(lambda *a, half=half: xla_shared(*a, half))
    ref_ms, r = bench(ref, q, keys, v1, lm, wk, wv, wm, reps=args.reps)
    for bm, nw, tcfg in CONFIGS[half]:
        rec = {"vals": "dual", "tcfg": tcfg, "half": half, "block_m": bm, "warps": nw, "b": b, "q": nq, "m": m,
               "ref_ms": round(ref_ms, 3)}
        try:
          f = jax.jit(lambda *a, half=half, bm=bm, nw=nw, tcfg=tcfg: dual(*a, half, bm, nw, tcfg))
          ms, o = bench(f, q, keys, v1, lm, wk, wv, wm, reps=args.reps)
          rec.update(ms=round(ms, 3), speedup=round(ref_ms / ms, 2),
                     max_err_old=float(jnp.max(jnp.abs(o[0] - r[0]))),
                     max_err_new=float(jnp.max(jnp.abs(o[2] - r[2]))))
        except Exception as e:
          rec.update(error=f"{type(e).__name__}: {str(e)[:400]}")
        print("FUSED", json.dumps(rec), flush=True)


if __name__ == "__main__":
  main()
