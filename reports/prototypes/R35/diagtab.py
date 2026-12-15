import json, glob, os, sys, numpy as np
D = os.path.dirname(os.path.abspath(__file__))
pre = sys.argv[1] if len(sys.argv) > 1 else "diag"
rows = {}
for p in sorted(glob.glob(f"{D}/out/{pre}_*.json")):
  r = json.load(open(p)); name = os.path.basename(p)[len(pre) + 1:-5]
  arm, env = name.split("_", 1)
  d = r.get("diag")
  if not d: continue
  m = {k: np.mean([x[k] for x in d]) for k in d[0]}
  m["final"] = np.mean([s["final"] for s in r["per_seed"]])
  m["exec"] = r["timings"][0]["exec_s"]; m["comp"] = r["timings"][0]["compile_s"]
  rows.setdefault(env, {})[arm] = m
arms = sorted({a for v in rows.values() for a in v})
print("| env | arm | used | eff | distinct obs | merge | split | blocked | final(2s) | comp/exec s |")
print("|---|---|---|---|---|---|---|---|---|---|")
for env in rows:
  for a in arms:
    if a in rows[env]:
      m = rows[env][a]
      print(f"| {env} | {a} | {m['used']:.0f} | {m['eff']:.1f} | {m['distinct_obs']:.0f} | {m['merge_rate']:.2f} | "
            f"{m['split_rate']:.2f} | {m['blocked_frac']:.2f} | {m['final']:.4f} | {m['comp']:.0f}/{m['exec']:.0f} |")
