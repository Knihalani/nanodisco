"""NanoDisco v4 full-suite bench: all gymnax discrete envs, 3 seeds each."""
import sys, json
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco_pixel_bench import run_bench

ENVS_A = ["Seaquest-MinAtar", "Catch-bsuite", "UmbrellaChain-bsuite", "DiscountingChain-bsuite", "MNISTBandit-bsuite", "SimpleBandit-bsuite"]
ENVS_B = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0", "FourRooms-misc", "FrozenLake-misc"]
envs = ENVS_A if sys.argv[1] == "A" else ENVS_B
out = {}
for env in envs:
    for seed in range(3):
        try:
            r = run_bench(env, artifact="artifacts/nanodisco_rule_v4.pkl", inner_steps=400, seed=seed)
            vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
            out[f"{env}_{seed}"] = {"final": float(sum(vals[-4:]) / 4), "peak": float(max(vals)),
                                    "curve": r["curve_interactions_greedyreturn"],
                                    "wall": r["wall_time_s"], "tput": r["throughput_trans_s"]}
            print(f"{env} seed{seed}: final {sum(vals[-4:])/4:.4f} peak {max(vals):.4f} wall {r['wall_time_s']:.0f}s", flush=True)
        except Exception as ex:
            print(f"FAIL {env} seed{seed}: {type(ex).__name__} {str(ex)[:150]}", flush=True)
            out[f"{env}_{seed}"] = {"error": str(ex)[:150]}
        json.dump(out, open(f"bench/nano_fullsuite_{sys.argv[1]}.json", "w"))
print("NANO SUITE DONE", flush=True)
