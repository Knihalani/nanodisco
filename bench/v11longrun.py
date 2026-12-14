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
for seed in [0, 1, 2, 3]:
    r = run_bench("MemoryChain-bsuite", artifact="artifacts/nanodisco_rule_v11exp.pkl", inner_steps=800, seed=seed)
    ys = np.array([c[1] for c in r["curve_interactions_greedyreturn"]])
    lh = ys[len(ys)//2:]
    print(f"v11 memchain s{seed}: 2nd-half mean {lh.mean():.4f} final4 {ys[-4:].mean():.4f} frac>0.1 {float(np.mean(ys>0.1)):.2f}", flush=True)
print("V11 LONGRUN DONE", flush=True)
