"""Generate per-env curve overlay data (nano mean across seeds vs disco greedy) for all envs."""
import json
import numpy as np

master = json.load(open("bench/full_benchmark_master.json"))
v4 = json.load(open("bench/pixel_v4_ms.json"))
nano_new = {}
for part in ("A", "B"):
    try:
        nano_new.update(json.load(open(f"bench/nano_fullsuite_{part}.json")))
    except FileNotFoundError:
        pass

out = {}
for env, m in sorted(master.items()):
    if m["disco"] is None:
        continue
    pts = {}
    # nano mean curve across seeds
    nano_curves = []
    for s in range(3):
        src = v4.get(f"{env}_{s}") or nano_new.get(f"{env}_{s}")
        if src and "curve" in src:
            nano_curves.append({int(x): v for x, v, _ in src["curve"]})
    if nano_curves:
        xs = sorted(set.intersection(*[set(c) for c in nano_curves]))
        stride = max(1, len(xs) // 14)
        for x in xs[::stride]:
            pts.setdefault(round(x / 1000, 1), {})["NanoDisco"] = round(float(np.mean([c[x] for c in nano_curves])), 4)
    # disco greedy curve
    for x, v in m["disco"]["greedy_curve"]:
        stride_d = max(1, len(m["disco"]["greedy_curve"]) // 12)
    for i, (x, v) in enumerate(m["disco"]["greedy_curve"]):
        if i % stride_d == 0 or i == len(m["disco"]["greedy_curve"]) - 1:
            pts.setdefault(round(x / 1000, 1), {})["DiscoRL"] = round(v, 4)
    items = []
    for x in sorted(pts):
        for src in ("NanoDisco", "DiscoRL"):
            if src in pts[x]:
                items.append('{ x: %s, %s: %s }' % (x, src, pts[x][src]))
    out[env] = "[" + ", ".join(items) + "]"

js = "const fullCurves = {\n" + "\n".join(f'  "{e}": {out[e]},' for e in out) + "\n};\n"
open("bench/fullcurves.js", "w").write(js)
print("envs:", len(out))
