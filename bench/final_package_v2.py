"""Package the wave-2 artifact: rule + group/catch agents + slots-1024 memconfig."""
import sys, pickle, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import numpy as np
import jax

def nparams(x):
    return sum(int(np.prod(v.shape)) for v in jax.tree.leaves(x) if hasattr(v, "shape"))

ck = pickle.load(open("artifacts/cma_v34wave2_ckpt.pkl", "rb"))
v1 = pickle.load(open("artifacts/nanodisco_rule_v1.pkl", "rb"))
rp = ck.get("best_rule", ck.get("rule"))
agents = dict(v1["agents"])  # default, catch, h128 initializations are random-init and carry over
art = {
    "format": "nanodisco-rule-v1",
    "rule": rp,
    "rule_module": "nanodisco.rule_episodic",
    "agents": agents,
    "memconfig": {"value_dim": 64, "slots": 1024},
    "provenance": {
        "source_checkpoint": "artifacts/cma_v34wave2_ckpt.pkl",
        "packaged": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "note": "wave2: heterogeneous 5-group x 6-family breadth polish (v33) + slots-1024 warm re-polish with evidential write-gate (v34)",
        "rule_params": nparams(rp),
        "agent_params": {k: nparams(a) for k, a in agents.items()},
    },
}
pickle.dump(art, open("artifacts/nanodisco_rule_v2.pkl", "wb"))
print("packaged artifacts/nanodisco_rule_v2.pkl rule_params", art["provenance"]["rule_params"])
