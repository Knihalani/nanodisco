"""Does v10 memorychain converge to stability at long deployment horizon (800 inner steps,
~500k interactions) or oscillate forever?  Answers whether recovery dominates asymptotically."""
import sys
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import numpy as np
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco_pixel_bench import run_bench
for seed in [0, 1]:
    r = run_bench("MemoryChain-bsuite", artifact="artifacts/nanodisco_rule_v10.pkl", inner_steps=800, seed=seed)
    curve = r["curve_interactions_greedyreturn"]
    ys = np.array([c[1] for c in curve])
    frac_high = float(np.mean(ys > 0.1))
    last_half = ys[len(ys)//2:]
    print(f"seed{seed}: frac-time-above-0.1 {frac_high:.2f} second-half mean {last_half.mean():.4f} min {last_half.min():.4f} final4 {ys[-4:].mean():.4f}", flush=True)
print("LONGRUN DONE", flush=True)
