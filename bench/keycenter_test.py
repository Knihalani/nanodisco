import sys, json
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
import numpy as np
from nanodisco_pixel_bench import run_bench

out = {}
for env in ("Breakout-MinAtar", "MemoryChain-bsuite", "SpaceInvaders-MinAtar", "Freeway-MinAtar"):
  for kc in (False, True):
    r = run_bench(env, artifact="artifacts/nanodisco_rule_v3_adv.pkl", inner_steps=400, seed=0, key_center=kc)
    curve = r["curve_interactions_greedyreturn"]
    vals = [v for _, v, _ in curve]
    finals = vals[-4:]
    out[f"{env}_kc{int(kc)}"] = {"final": float(np.mean(finals)), "peak": float(max(vals))}
    print(f"{env} key_center={kc}: final {np.mean(finals):.4f} peak {max(vals):.4f}", flush=True)
json.dump(out, open("bench/keycenter_results.json", "w"), indent=1)
