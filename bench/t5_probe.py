"""T5: T4 but pi_out kept from v8r — tests whether pi_out (6x-diverged bias) is the
arcade killer while other v7 heads keep memory/catch stability."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco_pixel_bench import run_bench

v7 = pickle.load(open("artifacts/nanodisco_rule_v7.pkl", "rb"))
r7 = v7["rule"] if "rule" in v7 else v7
v8r = pickle.load(open("artifacts/nanodisco_rule_v8r.pkl", "rb"))
r8 = dict(v8r["rule"])
rule = dict(r8)
for k in ["pi_mem", "lr_scale", "pi_gain", "assoc_temp", "write_gate", "assoc_decay", "nov_gain"]:
    if k in r7:
        rule[k] = r7[k]
rule["_contrast_dir"] = True
rule["_dirscale"] = 4.0
pickle.dump({"rule": rule, "best_rule": rule}, open("checkpoints/T5_composed.pkl", "wb"))
pickle.dump({"rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}, "meta": {}}, open("/tmp/t5art.pkl", "wb"))
for env in ["MemoryChain-bsuite", "Breakout-MinAtar", "SpaceInvaders-MinAtar", "Catch-bsuite"]:
    for seed in [0, 1]:
        try:
            r = run_bench(env, artifact="/tmp/t5art.pkl", inner_steps=400, seed=seed)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            print(f"T5 {env} seed{seed}: final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f}", flush=True)
        except Exception as ex:
            print(f"T5 {env} seed{seed}: FAIL {str(ex)[:80]}", flush=True)
print("T5 PROBE DONE", flush=True)
