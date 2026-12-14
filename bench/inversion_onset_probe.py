"""Measure the interaction-count of inversion onset on memorychain for overnight_final.
Determines whether 200-step discovery exposure (96k interactions) can see the collapse."""
import sys, pickle, os
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import numpy as np
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco_pixel_bench import run_bench

r = run_bench("MemoryChain-bsuite", artifact="checkpoints/overnight_final.pkl", inner_steps=400, seed=1)
curve = r["curve_interactions_greedyreturn"]
xs = np.array([c[0] for c in curve]); ys = np.array([c[1] for c in curve])
pk = int(np.argmax(ys))
print("peak", ys[pk], "at", xs[pk], "interactions")
print("post-peak drop:", " ".join(f"{int(x)}:{y:.2f}" for x, y in zip(xs[pk:pk+8], ys[pk:pk+8])))
neg = np.where(ys[pk:] < 0.5 * ys[pk])[0]
if len(neg):
    print("half-peak-loss at", xs[pk + neg[0]], "interactions")
print("total curve len", len(ys), "final", ys[-4:].mean())
