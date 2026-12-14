import sys
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco_pixel_bench import run_bench
for env in ["MemoryChain-bsuite", "Breakout-MinAtar", "SpaceInvaders-MinAtar", "Catch-bsuite", "UmbrellaChain-bsuite"]:
    for seed in [0, 1]:
        try:
            r = run_bench(env, artifact="checkpoints/repair_wave.pkl", inner_steps=400, seed=seed)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            print(f"REPAIR {env} seed{seed}: final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f}", flush=True)
        except Exception as ex:
            print(f"REPAIR {env} seed{seed}: FAIL {str(ex)[:80]}", flush=True)
print("REPAIR QUICKPROBE DONE", flush=True)
