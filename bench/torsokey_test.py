"""Torso-keyed memory: zero-shot pixel test vs obs-keyed baseline."""
import sys, json
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco_pixel_bench import run_bench

envs = sys.argv[1].split(",") if len(sys.argv) > 1 else ["Breakout-MinAtar", "Freeway-MinAtar"]
nseeds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
out = {}
for env_name in envs:
  for ks in ("obs", "torso"):
    finals, peaks = [], []
    for seed in range(nseeds):
      r = run_bench(env_name, artifact="artifacts/nanodisco_rule_v3_adv.pkl",
                    inner_steps=400, seed=seed, key_src=ks)
      finals.append(r["final_greedy"])
      curve = r["curve_interactions_greedyreturn"]
      peaks.append(max(v for _, v, _ in curve) if curve else 0.0)
    out[f"{env_name}/{ks}"] = {"final_mean": float(np.mean(finals)), "finals": finals,
                               "peak_mean": float(np.mean(peaks))}
    print(f"{env_name} {ks}: final {np.mean(finals):.4f} {np.round(finals,3)} peak {np.mean(peaks):.4f}", flush=True)
json.dump(out, open("bench/torsokey_results.json", "w"))
print("DONE")
