"""Final: NanoDisco v2 across benchmark suite, 3 seeds each."""
import sys, json, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco_pixel_bench import run_bench

BUDGET = 250_000
INNER = BUDGET // (20 * 32) + 1
ENVS = ["Breakout-MinAtar", "Asterix-MinAtar", "Freeway-MinAtar", "SpaceInvaders-MinAtar",
        "DeepSea-bsuite", "MemoryChain-bsuite"]

results = {}
for name in ENVS:
    seed_results = []
    for seed in (0, 1, 2):
        t0 = time.time()
        out = run_bench(name, artifact="artifacts/nanodisco_rule_v2.pkl", inner_steps=INNER, seed=seed)
        out["bench_wall_time"] = time.time() - t0
        seed_results.append(out)
        print(f"DONE {name} seed{seed}: final greedy {out['final_greedy']:.4f} wall {out['bench_wall_time']:.0f}s", flush=True)
    results[name] = {"seeds": seed_results,
                     "final_mean": float(sum(r["final_greedy"] for r in seed_results) / len(seed_results)),
                     "peak_mean": float(sum(max((x[1] for x in r["curve_interactions_greedyreturn"]), default=0.0) for r in seed_results) / len(seed_results))}
    json.dump(results, open("bench/nano_results_multi.json", "w"))
print("suite complete")
