"""Assemble equal-compute + overlay comparison data from multiseed nano runs and disco103 logs."""
import json, glob
import numpy as np

ENVS = ["Breakout-MinAtar", "Asterix-MinAtar", "Freeway-MinAtar", "SpaceInvaders-MinAtar", "DeepSea-bsuite", "MemoryChain-bsuite"]

def load_nano(env):
  d = json.load(open(f"bench/pixel_ms_{env}.json"))
  seeds = []
  for s in sorted(d, key=int):
    r = d[s]
    curve = r["curve_interactions_greedyreturn"]  # (interactions, greedy, None)
    seeds.append({
      "curve": [(x, v) for x, v, _ in curve],
      "wall": r["wall_time_s"],
      "tput": r["throughput_trans_s"],
      "final": r["final_greedy"],
    })
  return seeds

def mean_curve(seeds, key="curve"):
  # align on the union of interaction points of seed0 (all seeds same grid)
  xs = [x for x, _ in seeds[0][key]]
  out = []
  for i, x in enumerate(xs):
    vals = []
    for s in seeds:
      if i < len(s[key]):
        vals.append(s[key][i][1])
    out.append((x, float(np.mean(vals)), float(np.std(vals)), float(np.min(vals)), float(np.max(vals))))
  return out

result = {}
for env in ENVS:
  try:
    nano = load_nano(env)
  except FileNotFoundError:
    continue
  disco = json.load(open(f"bench/disco103_{env}.json"))
  mc = mean_curve(nano)
  finals = [s["final"] for s in nano]
  walls = [s["wall"] for s in nano]
  tputs = [s["tput"] for s in nano]
  peaks = [max(v for _, v in s["curve"]) if s["curve"] else None for s in nano]
  result[env] = {
    "nano_mean_curve": mc,  # (interactions, mean, std, min, max)
    "nano_final_mean": float(np.mean(finals)),
    "nano_final_std": float(np.std(finals)),
    "nano_peak_mean": float(np.mean(peaks)),
    "nano_seeds": len(nano),
    "nano_wall_mean": float(np.mean(walls)),
    "nano_tput_mean": float(np.mean(tputs)),
    "disco_curve": disco["greedy_curve"],
    "disco_wall": disco["wall_time_s"],
    "disco_tput": disco["throughput_trans_s"],
    "disco_final": disco["greedy_curve"][-1][1] if disco["greedy_curve"] else None,
    "disco_curve3": disco["greedy_curve"],
    "disco_peak": max(v for _, v, _ in disco["greedy_curve"]) if disco["greedy_curve"] else None,
  }
  print(f"{env}: nano {result[env]['nano_final_mean']:.4f}±{result[env]['nano_final_std']:.4f} ({len(nano)} seeds) vs disco {result[env]['disco_final']:.4f}")
json.dump(result, open("bench/easywins_data.json", "w"))
print("ASSEMBLED")
