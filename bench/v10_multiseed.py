"""Multi-seed rigor for v10: seeds 2,3 on the four key envs (0/1 already benched)."""
import sys
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import json
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco_pixel_bench import run_bench
out = {}
for env in ["MemoryChain-bsuite", "SpaceInvaders-MinAtar", "Breakout-MinAtar", "Catch-bsuite", "UmbrellaChain-bsuite"]:
    for seed in [2, 3]:
        try:
            r = run_bench(env, artifact="artifacts/nanodisco_rule_v10.pkl", inner_steps=400, seed=seed)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            fin = sum(vals[-4:]) / 4
            out[f"{env}|{seed}"] = {"final": fin, "peak": max(vals)}
            print(f"v10 {env} seed{seed}: final {fin:.4f} peak {max(vals):.4f}", flush=True)
        except Exception as ex:
            print(f"v10 {env} seed{seed}: FAIL {str(ex)[:80]}", flush=True)
        json.dump(out, open("bench/v10_multiseed.json", "w"))
print("MULTISEED DONE", flush=True)
