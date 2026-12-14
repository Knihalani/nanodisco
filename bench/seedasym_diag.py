"""Seed asymmetry diagnostic: why does seed1 reach perfect sustained memorychain on v10
while seed0 peaks then decays?  Measure write-mass magnitude + memory contrast over time."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import numpy as np
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco_pixel_bench import run_bench

# compare interaction-count-normalized curves for both seeds
for seed in [0, 1]:
    r = run_bench("MemoryChain-bsuite", artifact="artifacts/nanodisco_rule_v10.pkl", inner_steps=400, seed=seed)
    curve = r["curve_interactions_greedyreturn"]
    xs = np.array([c[0] for c in curve]); ys = np.array([c[1] for c in curve])
    pts = " ".join(f"{int(x//1000)}k:{y:.2f}" for x, y in zip(xs, ys))
    print(f"seed{seed} trajectory: {pts}", flush=True)
print("DIAG DONE", flush=True)
