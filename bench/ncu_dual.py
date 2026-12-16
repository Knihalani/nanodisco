"""One fused dual read at the discovery shape, for Nsight Compute.

  ncu --kernel-name nd_retr --launch-skip 1 --launch-count 1 --set full \
      python bench/ncu_dual.py [--half fp16] [--kind dual|single]

The first call compiles and runs once (skipped by --launch-skip 1); the second is the profiled
launch.  Knobs (ND_RETR_WMMA_*) are read from the environment as usual.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
os.environ.setdefault("ND_RETR_FUSED_BACKEND", "wmma")
import jax
import jax.numpy as jnp

from nanodisco.fused_retrieval import fused_dual_read, fused_softmax_read


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--half", default=None, choices=(None, "fp16"))
  ap.add_argument("--kind", default="dual", choices=("dual", "single"))
  ap.add_argument("--b", type=int, default=1152)
  ap.add_argument("--q", type=int, default=80)
  ap.add_argument("--m", type=int, default=1024)
  a = ap.parse_args()
  ks = jax.random.split(jax.random.PRNGKey(0), 6)
  dt = jnp.float16 if a.half else jnp.float32
  q = jax.random.normal(ks[0], (a.b, a.q, 64)) * 3.0
  keys = (jax.random.normal(ks[1], (a.b, a.m, 64)) / 8.0).astype(dt)
  vals = jax.random.normal(ks[2], (a.b, a.m, 64)).astype(dt)
  lm = jax.random.normal(ks[3], (a.b, a.m)) * 0.3
  written = jax.random.uniform(ks[4], (a.b, a.m)) < 0.02
  live = jax.random.uniform(ks[5], (a.b, a.m)) < 0.95
  if a.kind == "dual":
    fn = jax.jit(lambda q, k, v, l: fused_dual_read(q, k, v, l, l - 0.1, written, live=live, half=a.half))
  else:
    fn = jax.jit(lambda q, k, v, l: fused_softmax_read(q, k, l, (v,), half=a.half))
  for _ in range(2):
    jax.block_until_ready(fn(q, keys, vals, lm))
  print("NCU_DUAL done", a.kind, a.half, jax.devices()[0], flush=True)


if __name__ == "__main__":
  main()
