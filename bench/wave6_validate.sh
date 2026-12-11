#!/bin/bash
# Validation sequence for wave6 checkpoint, run when training completes.
set -x
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
P=/home/ubuntu/venvs/discorl/bin/python
cd /home/ubuntu/repos/nanodisco

# package wave6 as candidate artifact
cat > /tmp/pkg38.py <<'PYEOF'
import sys, pickle, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import numpy as np, jax
def nparams(x):
    return sum(int(np.prod(v.shape)) for v in jax.tree.leaves(x) if hasattr(v, "shape"))
ck = pickle.load(open("artifacts/cma_v38k150_ckpt.pkl", "rb"))
v2 = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
rp = ck.get("best_rule", ck.get("rule"))
art = {"format": "nanodisco-rule-v1", "rule": rp, "rule_module": "nanodisco.rule_episodic",
       "agents": dict(v2["agents"]), "memconfig": {"value_dim": 64, "slots": 1024},
       "provenance": {"source_checkpoint": "artifacts/cma_v38k150_ckpt.pkl",
                      "packaged": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                      "note": "v38: v2 + horizon-matched K150 strict breadth repolish",
                      "rule_params": nparams(rp)}}
pickle.dump(art, open("artifacts/nanodisco_rule_v38cand.pkl", "wb"))
print("packaged")
PYEOF
$P /tmp/pkg38.py

# narrow regression 2 seeds
$P bench/regression_eval.py artifacts/nanodisco_rule_v38cand.pkl 50001 50002 2>&1 | grep -E 'det:|stoch:|noisy:'

# catch curve 1 seed
cat > /tmp/catch38.py <<'PYEOF'
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import numpy as np
from catch_nano_eval import run_catch
art = pickle.load(open("artifacts/nanodisco_rule_v38cand.pkl", "rb"))
vals, inter = run_catch(art["rule"], art["agents"]["catch"], {"value_dim": 64, "slots": 1024}, seed=0)
finite = np.isfinite(vals)
pts = list(zip(inter[finite], vals[finite]))
first_pos = next((int(i) for i, v in pts if v > 0), None)
print(f"v38 catch: first-pos {first_pos} final {pts[-1][1]:.2f}")
PYEOF
$P /tmp/catch38.py 2>&1 | grep v38
