"""T4: v7 heads on v8r substrate — v8r was inversion-recovery-polished already;
if v7 heads add memorychain stability while v8r substrate keeps arcade quality,
composition could dominate both parents."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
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
HEADS = ["pi_out", "pi_mem", "lr_scale", "pi_gain", "assoc_temp", "write_gate", "assoc_decay", "nov_gain"]
rule = dict(r8)
for k in HEADS:
    if k in r7:
        rule[k] = r7[k]
rule["_contrast_dir"] = True
rule["_dirscale"] = 4.0
pickle.dump({"rule": rule, "best_rule": rule}, open("checkpoints/T4_composed.pkl", "wb"))
pickle.dump({"rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}, "meta": {}}, open("/tmp/t4art.pkl", "wb"))
for env in ["MemoryChain-bsuite", "Breakout-MinAtar", "SpaceInvaders-MinAtar", "Catch-bsuite"]:
    for seed in [0, 1]:
        try:
            r = run_bench(env, artifact="/tmp/t4art.pkl", inner_steps=400, seed=seed)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            print(f"T4 {env} seed{seed}: final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f}", flush=True)
        except Exception as ex:
            print(f"T4 {env} seed{seed}: FAIL {str(ex)[:80]}", flush=True)
print("T4 PROBE DONE", flush=True)
