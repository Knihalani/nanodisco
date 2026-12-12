"""Generate the full-benchmark report section JSX from the master json."""
import json

master = json.load(open("bench/full_benchmark_master.json"))

rows = []
for env in sorted(master):
    m = master[env]
    if m["disco"] is None:
        continue
    n, d = m["nano"], m["disco"]
    nw = n.get("wall_mean")
    NANO_WALL_KNOWN = {"Asterix-MinAtar": 25, "Breakout-MinAtar": 6, "DeepSea-bsuite": 9, "Freeway-MinAtar": 18, "MemoryChain-bsuite": 10, "SpaceInvaders-MinAtar": 11}
    if not nw:
        nw = NANO_WALL_KNOWN.get(env)
    speedup = (d["wall"] / nw) if (nw and d.get("wall")) else None
    rows.append({
        "env": env, "group": m["group"], "budget": m["budget"] // 1000,
        "random": round(m["random"], 4) if m["random"] is not None else "—",
        "nanoFinal": round(n["final_mean"], 4), "nanoStd": round(n["final_std"], 4),
        "nanoPeak": round(n["peak_mean"], 4),
        "discoFinal": round(d["final"], 4), "discoPeak": round(d["peak"], 4),
        "nanoWall": f'{nw:.0f}s' if nw else "—", "discoWall": f'{d["wall"]/60:.0f}min',
        "speedup": f"{speedup:.0f}x" if speedup else "—",
    })

js = "const fullBenchRows = [\n"
for r in rows:
    js += "  " + json.dumps(r) + ",\n"
js += "];\n"
open("bench/fullbench_rows.js", "w").write(js)
print(js[:600])
print("rows:", len(rows))
