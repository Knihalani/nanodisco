"""Asymptotic stability comparison: v10 vs v8r memorychain+catch at 800 inner steps,
4 seeds.  If convergence-to-stable is the real behavior, long-horizon mean is the
honest quality metric — 400-step finals are noise-dominated by transient oscillation."""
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
for art, name in [("artifacts/nanodisco_rule_v10.pkl", "v10"), ("artifacts/nanodisco_rule_v8r.pkl", "v8r")]:
    for env in ["MemoryChain-bsuite", "SpaceInvaders-MinAtar"]:
        for seed in [0, 1, 2, 3]:
            try:
                r = run_bench(env, artifact=art, inner_steps=800, seed=seed)
                ys = np.array([c[1] for c in r["curve_interactions_greedyreturn"]])
                lh = ys[len(ys)//2:]
                print(f"{name} {env} s{seed}: 2nd-half mean {lh.mean():.4f} final4 {ys[-4:].mean():.4f} frac>0.1 {float(np.mean(ys>0.1)):.2f}", flush=True)
            except Exception as ex:
                print(f"{name} {env} s{seed}: FAIL {str(ex)[:70]}", flush=True)
print("LONGCOMPARE DONE", flush=True)
