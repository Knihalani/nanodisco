"""Assemble final benchmark JSONs into a comparison table."""
import json, glob, sys
import numpy as np

def load(pattern):
    out = {}
    for f in glob.glob(pattern):
        d = json.load(open(f))
        key = d.get("env") or f
        out[key] = d
    return out

def summarize():
    disco = {}
    for f in glob.glob("bench/disco103_*-MinAtar.json") + glob.glob("bench/disco103_*bsuite.json"):
        d = json.load(open(f))
        disco[d["env"]] = d
    nano = json.load(open("bench/nano_results.json")) if glob.glob("bench/nano_results.json") else {}
    rows = []
    for env in sorted(set(list(disco) + list(nano))):
        row = {"env": env}
        if env in disco and "curve" in disco[env]:
            c = disco[env]["curve"]
            row["disco_final_rew_rate"] = round(c[-1][1], 4)
            row["disco_wall_s"] = round(disco[env]["wall_time_s"], 0)
            row["disco_throughput"] = round(disco[env]["throughput_trans_s"], 0)
            row["disco_interactions"] = disco[env]["total_interactions"]
        if env in nano and "final_greedy" in nano[env]:
            row["nano_final_rew_rate"] = round(nano[env]["final_greedy"], 4) if nano[env]["final_greedy"] is not None else None
            row["nano_wall_s"] = round(nano[env]["wall_time_s"], 0)
            row["nano_throughput"] = round(nano[env]["throughput_trans_s"], 0)
            row["nano_interactions"] = nano[env]["total_interactions"]
        rows.append(row)
    return rows

if __name__ == "__main__":
    for r in summarize():
        print(r)
