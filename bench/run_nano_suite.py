"""Run NanoDisco v2 across the same benchmark suite."""
import sys, json, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco_pixel_bench import run_bench

BUDGET = 250_000
INNER = BUDGET // (20 * 32) + 1
ENVS = ["Breakout-MinAtar", "Asterix-MinAtar", "Freeway-MinAtar", "SpaceInvaders-MinAtar",
        "DeepSea-bsuite", "MemoryChain-bsuite"]
artifact = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v2.pkl"

results = {}
for name in ENVS:
    t0 = time.time()
    try:
        out = run_bench(name, artifact=artifact, inner_steps=INNER)
        out["bench_wall_time"] = time.time() - t0
        results[name] = out
        print(f"DONE {name}: final greedy {out['final_greedy']} wall {out['bench_wall_time']:.0f}s throughput {out['throughput_trans_s']:.0f}/s", flush=True)
    except Exception as ex:
        print(f"FAIL {name}: {type(ex).__name__} {str(ex)[:200]}", flush=True)
        results[name] = {"error": str(ex)[:200]}
    json.dump(results, open("bench/nano_results.json", "w"))
print("suite complete")
