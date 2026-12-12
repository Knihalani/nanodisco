"""Does wider memory stabilize extended catch? slots 1024 vs 2048, extended budget."""
import sys, pickle, time, json
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
import jax
from catch_nano_eval import run_catch

d = pickle.load(open("artifacts/nanodisco_rule_v3_adv.pkl", "rb"))
rp = d["rule"]
agent = d["agents"].get("catch")

for slots in (2048,):
  memconfig = {"value_dim": 64, "slots": slots}
  for seed in (0, 1):
    vals, interactions = run_catch(rp, agent, memconfig, seed=seed, inner_steps=1900)
    curve = [(int(i), float(v)) for v, i in zip(vals, interactions) if np.isfinite(v)]
    late = [v for x, v in curve if x > 500000]
    pos = next((x for x, v in curve if v > 0), None)
    print(f"slots{slots} seed{seed}: positive {pos} late(>500k) mean {np.mean(late):.3f} min {min(late):.3f} final {curve[-1][1]:.3f}", flush=True)
