"""Run Disco103 on a single env with explicit seed."""
import sys, json, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
sys.path.insert(0, "/home/ubuntu/repos/disco_rl_upstream")
from disco103_bench import run_bench

name = sys.argv[1]
budget = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
steps = budget // 58 + 1
t0 = time.time()
out = run_bench(name, num_steps=steps, seed=seed, log_every=500)
out["bench_wall_time"] = time.time() - t0
safe = name.replace("/", "_")
json.dump(out, open(f"bench/disco103_{safe}_s{seed}.json", "w"))
print(f"DONE {name} s{seed}: wall {out['bench_wall_time']:.0f}s")
