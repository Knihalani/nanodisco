"""Consolidate all benchmark data into one master JSON for the report."""
import json
import numpy as np

def nano_stats(entries, budget=None):
    finals, peaks, walls = [], [], []
    for e in entries:
        if "final" not in e:
            continue
        if budget and "curve" in e:
            vals = [(x, v) for x, v, _ in e["curve"] if x <= budget]
            if vals:
                vv = [v for _, v in vals]
                k = max(1, len(vv) // 4)
                finals.append(float(np.mean(vv[-k:])))
                peaks.append(float(max(vv)))
                walls.append(e.get("wall", 0))
                continue
        finals.append(e["final"]); peaks.append(e["peak"]); walls.append(e.get("wall", 0))
    return {"final_mean": float(np.mean(finals)), "final_std": float(np.std(finals)),
            "peak_mean": float(np.mean(peaks)), "wall_mean": float(np.mean(walls)) if walls else None,
            "n": len(finals)}

def disco_stats(d, budget):
    gc = [(x, v) for x, v, _ in d["greedy_curve"] if x <= budget]
    if not gc:
        gc = d["greedy_curve"][:1]
    vals = [v for _, v in gc]
    final = float(vals[-1])
    peak = float(max(vals))
    return {"final": final, "peak": peak, "wall": d["wall_time_s"], "tput": d["throughput_trans_s"],
            "greedy_curve": gc}

master = {}

# ---- original 6 envs: nano pixel_v4_ms (250k, 3 seeds), disco103 250k
v4 = json.load(open("bench/pixel_v4_ms.json"))
rb = json.load(open("bench/random_baselines_full.json"))
RANDOM6 = {"Asterix-MinAtar": 0.01, "Breakout-MinAtar": 0.04, "DeepSea-bsuite": 0.0001,
           "Freeway-MinAtar": 0.0001, "MemoryChain-bsuite": 0.0028, "SpaceInvaders-MinAtar": 0.073}
for env in ["Asterix-MinAtar", "Breakout-MinAtar", "DeepSea-bsuite", "Freeway-MinAtar", "MemoryChain-bsuite", "SpaceInvaders-MinAtar"]:
    entries = [v4[f"{env}_{s}"] for s in range(3) if f"{env}_{s}" in v4]
    ns = nano_stats(entries)
    try:
        dd = json.load(open(f"bench/disco103_{env}.json"))
        ds = disco_stats(dd, 250_000)
    except FileNotFoundError:
        ds = None
    master[env] = {"group": "MinAtar" if "MinAtar" in env else "bsuite", "budget": 250000,
                   "random": RANDOM6[env], "nano": ns, "disco": ds}

# ---- new envs: nano fullsuite A/B, disco100k
for part in ("A", "B"):
    try:
        d = json.load(open(f"bench/nano_fullsuite_{part}.json"))
    except FileNotFoundError:
        continue
    envs = sorted({k.rsplit("_", 1)[0] for k in d})
    for env in envs:
        entries = [d[f"{env}_{s}"] for s in range(3) if f"{env}_{s}" in d and "final" in d.get(f"{env}_{s}", {})]
        if not entries:
            continue
        ns = nano_stats(entries, budget=100000)
        grp = "MinAtar" if "MinAtar" in env else ("bsuite" if "bsuite" in env else "classic")
        master.setdefault(env, {"group": grp, "budget": 100000, "random": rb.get(env),
                                "nano": ns, "disco": None})

import os
for f in os.listdir("bench"):
    if f.startswith("disco103_") and f.endswith(".json") and not any(x in f for x in ("Asterix", "Breakout", "DeepSea", "MemoryChain", "Freeway", "SpaceInvaders")):
        env = f[len("disco103_"):-len(".json")]
        dd = json.load(open(f"bench/{f}"))
        if "greedy_curve" not in dd:
            continue
        if env in master:
            master[env]["disco"] = disco_stats(dd, master[env]["budget"])

json.dump(master, open("bench/full_benchmark_master.json", "w"), indent=1)
for env in sorted(master):
    m = master[env]
    nf = m["nano"]["final_mean"]; df = m["disco"]["final"] if m["disco"] else None
    print(f'{env:28s} rnd {m["random"] if m["random"] is not None else float("nan"):+.4f} nano {nf:+.4f} peak {m["nano"]["peak_mean"]:+.4f} disco {df if df is not None else "pending"}')
print("CONSOLIDATED", len(master))
