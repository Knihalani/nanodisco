"""ND_DENSE_SPLIT numerics: split-fp16 products vs fp32 (forward and both gradients), incl. vmap,
large and tiny magnitudes.  Runs on any backend (CPU computes the fp16 products exactly in fp32
accumulation too, so this checks the algebra; the T4 checks tensor-core rounding).

  python bench/test_dense_split.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import jax
import jax.numpy as jnp
from nanodisco import core

rng = np.random.default_rng(0)
worst = 0.0
for scale_x, scale_w, shape in ((1.0, 0.2, (24, 64)), (300.0, 0.05, (7, 24, 96)), (1e-3, 3.0, (48, 192)),
                                (1e5, 1e-4, (24, 64))):
  x = jnp.asarray(rng.normal(size=shape) * scale_x, jnp.float32)
  w = jnp.asarray(rng.normal(size=(shape[-1], 72)) * scale_w, jnp.float32)
  ref = lambda x, w: jnp.einsum("...i,io->...o", x, w, precision="highest")
  y, yr = core.split_matmul(x, w), ref(x, w)
  g = jnp.asarray(rng.normal(size=yr.shape), jnp.float32)
  dx, dw = jax.vjp(core.split_matmul, x, w)[1](g)
  dxr, dwr = jax.vjp(ref, x, w)[1](g)
  for name, a, b in (("y", y, yr), ("dx", dx, dxr), ("dw", dw, dwr)):
    err = float(jnp.max(jnp.abs(a - b)) / (jnp.max(jnp.abs(b)) + 1e-30))
    worst = max(worst, err)
    print(f"{str(shape):14s} x*{scale_x:g} w*{scale_w:g} {name:2s} max err / max|ref| {err:.2e}", flush=True)
# vmapped (per-lane weights), as in discovery
xs = jnp.asarray(rng.normal(size=(5, 24, 64)), jnp.float32)
ws = jnp.asarray(rng.normal(size=(5, 64, 32)) * 0.1, jnp.float32)
yv = jax.vmap(core.split_matmul)(xs, ws)
err = float(jnp.max(jnp.abs(yv - jnp.einsum("lbi,lio->lbo", xs, ws, precision="highest"))))
print("vmap max abs err", f"{err:.2e}")
worst = max(worst, err)
assert worst < 5e-6, worst
print("DENSE SPLIT TEST PASS (worst relative error %.2e)" % worst)
