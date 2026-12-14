"""Interpolation sweep: 0.3/0.7 v7-head blends, memorychain 800-step longrun 4 seeds each —
does convergence probability scale with blend?"""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import numpy as np
import nanodisco.compilecache as _cc
_cc.enable()
import jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco_pixel_bench import run_bench

v7 = pickle.load(open("artifacts/nanodisco_rule_v7.pkl", "rb"))
r7 = v7["rule"] if "rule" in v7 else v7
v8r = pickle.load(open("artifacts/nanodisco_rule_v8r.pkl", "rb"))
r8 = dict(v8r["rule"])

def blend_tree(a, b, t):
    if isinstance(a, dict):
        return {k: blend_tree(a[k], b[k], t) for k in a}
    return (1 - t) * a + t * b

for t in [0.3, 0.7]:
    rule = dict(r8)
    for k in ["pi_mem", "lr_scale", "pi_gain", "assoc_temp", "write_gate", "assoc_decay"]:
        if k in r7:
            rule[k] = blend_tree(r8[k], r7[k], t)
    rule["_contrast_dir"] = True
    rule["_dirscale"] = 4.0
    p = f"/tmp/interp_{t}.pkl"
    pickle.dump({"rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}, "meta": {}}, open(p, "wb"))
    means = []
    for seed in [0, 1, 2, 3]:
        try:
            r = run_bench("MemoryChain-bsuite", artifact=p, inner_steps=800, seed=seed)
            ys = np.array([c[1] for c in r["curve_interactions_greedyreturn"]])
            lh = ys[len(ys)//2:]
            means.append(lh.mean())
            print(f"t={t} s{seed}: 2nd-half mean {lh.mean():.4f} frac>0.1 {float(np.mean(ys>0.1)):.2f}", flush=True)
        except Exception as ex:
            print(f"t={t} s{seed}: FAIL {str(ex)[:70]}", flush=True)
    print(f"t={t} 4seed longrun mean: {np.mean(means):.4f}", flush=True)
print("SWEEP DONE", flush=True)
