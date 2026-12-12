"""Re-run the pixel benchmark suite for a candidate artifact (3 seeds x 6 envs)."""
import sys, time, json
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
from nanodisco_pixel_bench import run_bench

artifact = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/adv_best.pkl"
label = sys.argv[2] if len(sys.argv) > 2 else "adv"
BUDGET = 250_000
INNER = BUDGET // (20 * 32) + 1
ENVS = ["Breakout-MinAtar", "Asterix-MinAtar", "Freeway-MinAtar", "SpaceInvaders-MinAtar",
        "DeepSea-bsuite", "MemoryChain-bsuite"]
results = {}
for name in ENVS:
    seed_results = []
    for seed in (0, 1, 2):
        t0 = time.time()
        out = run_bench(name, artifact=artifact, inner_steps=INNER, seed=seed)
        out["bench_wall_time"] = time.time() - t0
        seed_results.append(out)
        print(f"DONE {name} seed{seed}: final {out['final_greedy']:.4f} wall {out['bench_wall_time']:.0f}s", flush=True)
    results[name] = {"seeds": [{"final": r["final_greedy"], "wall": r["bench_wall_time"],
                                "peak": max((x[1] for x in r["curve_interactions_greedyreturn"]), default=0.0)} for r in seed_results],
                     "final_mean": float(sum(r["final_greedy"] for r in seed_results) / len(seed_results)),
                     "peak_mean": float(sum(max((x[1] for x in r["curve_interactions_greedyreturn"]), default=0.0) for r in seed_results) / len(seed_results))}
    json.dump(results, open(f"bench/pixel_rebench_{label}.json", "w"))
print("pixel rebench complete", label, flush=True)
