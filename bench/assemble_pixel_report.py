"""Assemble the pixel benchmark section into the HTML report."""
import json, glob, re
import numpy as np

RANDOM_BASELINE = {
    "Breakout-MinAtar": 0.040, "Asterix-MinAtar": 0.010, "Freeway-MinAtar": 0.0001,
    "SpaceInvaders-MinAtar": 0.073, "DeepSea-bsuite": 0.0001, "MemoryChain-bsuite": 0.0028,
}

def load_disco():
    out = {}
    for f in glob.glob("bench/disco103_*.json"):
        d = json.load(open(f))
        out[d["env"]] = d
    return out

def interp_curve(curve, xs):
    """interpolate curve [(x,y,t)] onto xs grid"""
    if not curve: return [None] * len(xs)
    px = [c[0] for c in curve]; py = [c[1] for c in curve]
    out = []
    for x in xs:
        v = np.interp(x, px, py, left=np.nan, right=np.nan)
        out.append(round(float(v), 4) if np.isfinite(v) else None)
    return out

def build():
    disco = load_disco()
    nano = json.load(open("bench/nano_results_multi.json"))
    rows = []
    curves_js = []
    for env in sorted(set(list(disco) + list(nano))):
        row = {"env": env, "random": RANDOM_BASELINE.get(env)}
        if env in nano:
            nd = nano[env]
            finals = [r["final_greedy"] for r in nd["seeds"]]
            peaks = [max((x[1] for x in r["curve_interactions_greedyreturn"]), default=0.0) for r in nd["seeds"]]
            row["nano_final"] = round(float(np.mean(finals)), 4)
            row["nano_peak"] = round(float(np.mean(peaks)), 4)
            row["nano_wall"] = round(float(np.mean([r["wall_time_s"] for r in nd["seeds"]])), 0)
            row["nano_tput"] = round(float(np.mean([r["throughput_trans_s"] for r in nd["seeds"]])), 0)
        if env in disco and "greedy_curve" in disco[env]:
            dd = disco[env]
            g = dd["greedy_curve"]
            row["disco_final"] = round(g[-1][1], 4)
            row["disco_peak"] = round(max(x[1] for x in g), 4)
            row["disco_wall"] = round(dd["wall_time_s"], 0)
            row["disco_tput"] = round(dd["throughput_trans_s"], 0)
        rows.append(row)
        # curve chart data on shared x grid (thousands of interactions)
        xs = list(range(0, 251, 25))
        if env in nano and env in disco:
            nano_mean_curve = None
            seed_curves = []
            for r in nano[env]["seeds"]:
                seed_curves.append(interp_curve(r["curve_interactions_greedyreturn"], [x * 1000 for x in xs]))
            nano_mean = []
            for i in range(len(xs)):
                vals = [sc[i] for sc in seed_curves if sc[i] is not None]
                nano_mean.append(round(float(np.mean(vals)), 4) if vals else None)
            disco_interp = interp_curve(disco[env]["greedy_curve"], [x * 1000 for x in xs])
            pts = []
            for i, x in enumerate(xs):
                ent = {"x": x}
                if nano_mean[i] is not None: ent["NanoDisco"] = nano_mean[i]
                if disco_interp[i] is not None: ent["DiscoRL"] = disco_interp[i]
                pts.append(ent)
            curves_js.append((env, pts))
    return rows, curves_js

if __name__ == "__main__":
    rows, curves = build()
    for r in rows:
        print(r)
    json.dump({"rows": rows, "curves": curves}, open("bench/pixel_report_data.json", "w"))
