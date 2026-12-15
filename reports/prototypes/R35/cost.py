import json, glob, os, sys, numpy as np
pre = sys.argv[1] if len(sys.argv) > 1 else "v2"
arms = ["off", "ce64", "ex64", "orc64", "rec64", "ex96s10", "ce256", "orc256"]
envs = sorted({os.path.basename(p).split("_", 2)[2][:-5] for p in glob.glob(f"out/{pre}_*.json")})
tot = {}
print("| env | " + " | ".join(arms) + " |"); print("|---|" + "---|" * len(arms))
for e in envs:
  cells = []
  for a in arms:
    p = f"out/{pre}_{a}_{e}.json"
    if not os.path.exists(p): cells.append("-"); continue
    t = json.load(open(p))["timings"][0]; tot.setdefault(a, [0, 0]); tot[a][0] += t["compile_s"]; tot[a][1] += t["exec_s"]
    cells.append(f"{t['compile_s']:.0f}/{t['exec_s']:.0f}")
  print(f"| {e} | " + " | ".join(cells) + " |")
print("| **total compile/exec s** | " + " | ".join(f"{tot[a][0]:.0f}/{tot[a][1]:.0f}" for a in arms) + " |")
print("| exec vs ce64 | " + " | ".join(f"x{tot[a][1]/tot['ce64'][1]:.2f}" for a in arms) + " |")
