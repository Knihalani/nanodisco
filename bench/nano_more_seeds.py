"""Extend nano breadth envs to seeds 3-7."""
import sys, json
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco_pixel_bench import run_bench

ENVS = {"A": ["Seaquest-MinAtar", "Catch-bsuite", "UmbrellaChain-bsuite", "DiscountingChain-bsuite", "MNISTBandit-bsuite", "SimpleBandit-bsuite"],
        "B": ["CartPole-v1", "Acrobot-v1", "MountainCar-v0", "FourRooms-misc", "FrozenLake-misc"]}
envs = ENVS[sys.argv[1]]
out = {}
for env in envs:
    for seed in (3, 4, 5, 6, 7):
        try:
            r = run_bench(env, artifact="artifacts/nanodisco_rule_v4.pkl", inner_steps=400, seed=seed)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            out[f"{env}_{seed}"] = {"final": float(sum(vals[-4:]) / 4), "peak": float(max(vals)),
                                    "curve": r["curve_interactions_greedyreturn"],
                                    "wall": r["wall_time_s"], "tput": r["throughput_trans_s"]}
            print(f"{env} s{seed}: final {sum(vals[-4:])/4:.4f}", flush=True)
        except Exception as ex:
            print(f"FAIL {env} s{seed}: {str(ex)[:100]}", flush=True)
        json.dump(out, open(f"bench/nano_fullsuite_{sys.argv[1]}_s37.json", "w"))
print("DONE")
