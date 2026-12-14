"""Parameter-space composition: transplant v7 parameter groups into overnight_final,
test memorychain inversion + std axes zero-shot.  v7 sustained memorychain 0.165 both
seeds; overnight_final dominates exact-regret axes.  If a composition dominates both,
it's a free pareto improvement."""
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
onf = pickle.load(open("checkpoints/overnight_final.pkl", "rb"))
ro = dict(onf.get("rule") or onf.get("best_rule"))

HEADS = ["pi_out", "pi_mem", "lr_scale", "pi_gain", "assoc_temp", "write_gate", "assoc_decay", "nov_gain"]
variants = {
    "T1_writeheads": ["write_gate", "assoc_temp", "assoc_decay", "pi_gain"],
    "T2_allheads": HEADS,
    "T3_gateonly": ["write_gate"],
}
results = {}
for name, keys in variants.items():
    rule = dict(ro)
    for k in keys:
        if k in r7:
            rule[k] = r7[k]
    rule["_contrast_dir"] = True
    rule["_dirscale"] = 4.0
    p = f"/tmp/transplant_{name}.pkl"
    pickle.dump({"rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}, "meta": {}}, open(p, "wb"))
    row = {}
    for seed in [0, 1]:
        try:
            r = run_bench("MemoryChain-bsuite", artifact=p, inner_steps=400, seed=seed)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            row[f"mc{seed}"] = (sum(vals[-4:]) / 4, max(vals))
            print(f"{name} memchain seed{seed}: final {row[f'mc{seed}'][0]:.4f} peak {row[f'mc{seed}'][1]:.4f}", flush=True)
        except Exception as ex:
            print(f"{name} memchain seed{seed}: FAIL {str(ex)[:80]}", flush=True)
    results[name] = row
print("TRANSPLANT DONE", flush=True)
