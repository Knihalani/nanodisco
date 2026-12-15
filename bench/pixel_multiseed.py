"""Multi-seed pixel rebench with full curves — one env per process invocation."""
import sys, os, json, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco_pixel_bench import run_bench
from nanodisco.suite import run_bench_seeds

env_name = sys.argv[1]
artifact = sys.argv[2] if len(sys.argv) > 2 else "artifacts/nanodisco_rule_v3_adv.pkl"
nseeds = int(sys.argv[3]) if len(sys.argv) > 3 else 8
out = {}
if os.environ.get("ND_LEGACY_BENCH", "0") == "1":
  for seed in range(nseeds):
    r = run_bench(env_name, artifact=artifact, inner_steps=400, seed=seed)
    out[seed] = r
    print(f"{env_name} seed {seed}: final {r['final_greedy']:.4f} wall {r['wall_time_s']:.1f}s tput {r['throughput_trans_s']:.0f}", flush=True)
else:
  # compile-once suite path: all seeds in one program (wall_time_s amortised)
  for seed, r in enumerate(run_bench_seeds(env_name, artifact=artifact, seeds=tuple(range(nseeds)), inner_steps=400,
                                                exact=os.environ.get("ND_SUITE_FAST", "0") != "1")):
    out[seed] = r
    print(f"{env_name} seed {seed}: final {r['final_greedy']:.4f} wall {r['wall_time_s']:.1f}s tput {r['throughput_trans_s']:.0f}", flush=True)
json.dump(out, open(f"bench/pixel_ms_{env_name}.json", "w"))
print("DONE", env_name, flush=True)
