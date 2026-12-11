"""Run Disco103 across the benchmark suite, saving full metrics JSON."""
import sys, json, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
sys.path.insert(0, "/home/ubuntu/repos/disco_rl_upstream")
from disco103_bench import run_bench

BUDGET = 250_000
# steps needed: interactions per step = rollout_len(29) * num_envs(2) = 58
STEPS = BUDGET // 58 + 1
ENVS = ["Breakout-MinAtar", "Asterix-MinAtar", "Freeway-MinAtar", "SpaceInvaders-MinAtar",
        "DeepSea-bsuite", "MemoryChain-bsuite"]

results = {}
for name in ENVS:
    t0 = time.time()
    try:
        out = run_bench(name, num_steps=STEPS, log_every=200)
        out["bench_wall_time"] = time.time() - t0
        results[name] = out
        print(f"DONE {name}: final meanrew {out['curve'][-1][1]:.3f} wall {out['bench_wall_time']:.0f}s throughput {out['throughput_trans_s']:.0f}/s", flush=True)
    except Exception as ex:
        print(f"FAIL {name}: {type(ex).__name__} {str(ex)[:200]}", flush=True)
        results[name] = {"error": str(ex)[:200]}
    json.dump(results, open("bench/disco103_results.json", "w"))
print("suite complete")
