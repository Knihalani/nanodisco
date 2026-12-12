"""Extended Catch curve — NanoDisco to full DiscoRL-comparable interaction budget."""
import sys, pickle, time, json
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
import jax
from catch_nano_eval import run_catch
from nanodisco import agent as compact_agent

art = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v3_adv.pkl"
d = pickle.load(open(art, "rb"))
rp = d["rule"]
agent = d["agents"].get("catch")
memconfig = d.get("memconfig", {"value_dim": 64, "slots": 1024})
out = {}
for seed in (0, 1, 2):
  t0 = time.time()
  vals, interactions = run_catch(rp, agent, memconfig, seed=seed, inner_steps=1900)
  wall = time.time() - t0
  curve = [(int(i), float(v)) for v, i in zip(vals, interactions) if np.isfinite(v)]
  out[seed] = {"curve": curve, "wall": wall}
  print(f"seed {seed}: final {curve[-1][1]:.3f} wall {wall:.0f}s", flush=True)
json.dump(out, open("bench/catch_extended_v3.json", "w"))
print("DONE catch extended")
