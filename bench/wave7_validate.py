"""Validate wave7 pixel-polished candidate: narrow MDP regression + catch + pixel transfer."""
import sys, pickle, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import jax

def nparams(x):
    return sum(int(np.prod(v.shape)) for v in jax.tree.leaves(x) if hasattr(v, "shape"))

# package candidate
ck = pickle.load(open("artifacts/cma_v39pixel_ckpt.pkl", "rb"))
v2 = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
rp = ck.get("best_rule", ck.get("rule"))
art = {"format": "nanodisco-rule-v1", "rule": rp, "rule_module": "nanodisco.rule_episodic",
       "agents": dict(v2["agents"]), "memconfig": {"value_dim": 64, "slots": 1024},
       "provenance": {"source_checkpoint": "artifacts/cma_v39pixel_ckpt.pkl",
                      "packaged": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                      "note": "v39: v2 + pixel-inclusive strict polish (freeway/breakout/asterix)",
                      "rule_params": nparams(rp)}}
pickle.dump(art, open("artifacts/nanodisco_rule_v3cand.pkl", "wb"))
print("packaged v3cand", flush=True)

# narrow regression quick (1 seed)
from regression_eval import run_suite
rows = run_suite("artifacts/nanodisco_rule_v3cand.pkl", seeds=(50001,))

# catch quick
from catch_nano_eval import run_catch
vals, inter = run_catch(art["rule"], art["agents"]["catch"], {"value_dim": 64, "slots": 1024}, seed=0)
finite = np.isfinite(vals)
pts = list(zip(inter[finite], vals[finite]))
first_pos = next((int(i) for i, v in pts if v > 0), None)
print(f"v39 catch: first-pos {first_pos} final {pts[-1][1]:.2f}", flush=True)
