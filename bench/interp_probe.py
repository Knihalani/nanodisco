"""Parameter interpolation: blend v7 heads into v8r at 0.5 — interpolation in parameter
space sometimes preserves both regimes.  Test memorychain/spaceinv convergence seeds 0-3."""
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

rule = dict(r8)
for k in ["pi_mem", "lr_scale", "pi_gain", "assoc_temp", "write_gate", "assoc_decay"]:
    if k in r7:
        rule[k] = blend_tree(r8[k], r7[k], 0.5)
rule["_contrast_dir"] = True
rule["_dirscale"] = 4.0
pickle.dump({"rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}, "meta": {}}, open("/tmp/interp_art.pkl", "wb"))
for env in ["MemoryChain-bsuite", "SpaceInvaders-MinAtar", "Catch-bsuite"]:
    for seed in [0, 1, 2, 3]:
        try:
            r = run_bench(env, artifact="/tmp/interp_art.pkl", inner_steps=400, seed=seed)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            print(f"interp {env} s{seed}: final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f}", flush=True)
        except Exception as ex:
            print(f"interp {env} s{seed}: FAIL {str(ex)[:70]}", flush=True)
print("INTERP DONE", flush=True)
