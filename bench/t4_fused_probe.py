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

from nanodisco.fused_retrieval import fused_softmax_read, reference_softmax_read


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
  args = ap.parse_args()
  print("DEVICE", jax.devices()[0].device_kind, jax.default_backend(), flush=True)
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
      for bm in (64, 128):
        for nw in (4, 8):
          rec = {"vals": vals_name, "half": half, "block_m": bm, "warps": nw, "b": b, "q": nq, "m": m,
                 "ref_ms": round(ref_ms, 3)}
          try:
            f = lambda q, k, l, *v, half=half, bm=bm, nw=nw: fused_softmax_read(
                q, k, l, v, half=half, block_m=bm, num_warps=nw)
            ms, (f_out, f_iz) = bench(f, q, keys, lm, *vals, reps=args.reps)
            err = max(float(jnp.max(jnp.abs(a - c))) for a, c in zip(r_out, f_out))
            zerr = float(jnp.max(jnp.abs(r_iz - f_iz) / r_iz))
            rec.update(ms=round(ms, 3), speedup=round(ref_ms / ms, 2), max_err=err, invz_rel_err=zerr)
          except Exception as e:  # report and continue
            rec.update(error=f"{type(e).__name__}: {str(e)[:400]}")
          print("FUSED", json.dumps(rec), flush=True)


if __name__ == "__main__":
  main()
