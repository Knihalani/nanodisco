"""Zero-shot control-env probe: MountainCar/Acrobot/DeepSea + reference rows.
Usage: python bench/control_probe.py <artifact.pkl> <tag>"""
import sys, json
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco_pixel_bench import run_bench

art = sys.argv[1]
tag = sys.argv[2]
out = {}
for env in ["MountainCar-v0", "Acrobot-v1", "DeepSea-bsuite", "Catch-bsuite", "MemoryChain-bsuite"]:
    for seed in range(2):
        try:
            r = run_bench(env, artifact=art, inner_steps=400, seed=seed)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            out[f"{env}_{seed}"] = {"final": float(sum(vals[-4:]) / 4), "peak": float(max(vals))}
            print(f"{env} seed{seed}: final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f}", flush=True)
        except Exception as ex:
            print(f"FAIL {env} seed{seed}: {type(ex).__name__} {str(ex)[:120]}", flush=True)
            out[f"{env}_{seed}"] = {"error": str(ex)[:120]}
        json.dump(out, open(f"bench/control_{tag}.json", "w"))
print("CONTROL PROBE DONE", flush=True)
