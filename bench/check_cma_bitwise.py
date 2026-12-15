"""Tiny adversarial groups-CMA bitwise check: python bench/check_cma_bitwise.py TREE OUT.pkl [SEED].
Prints RESULT {hist, best, sha}; compare sha across trees (base 9d056a9: f7e45a77...)."""
import sys, os, pickle, hashlib
tree, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.path.insert(0, tree); os.chdir(tree)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
import numpy as np, jax
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1; rule_episodic.CONTRAST_DIR = True
from nanodisco.envgroups import GROUP_CONFIGS
from nanodisco.discovery.blackbox_groups import cma_refine_groups
d = pickle.load(open("checkpoints/round11_wave.pkl", "rb"))
rule = dict(d.get("best_rule") or d["rule"])
snap, info = cma_refine_groups(rule_episodic, rule, {"value_dim": 64, "slots": 64}, batch=4, scen_per_group=2, pop=6, iters=3,
    inner_steps=10, groups=[GROUP_CONFIGS[0], GROUP_CONFIGS[2]], pi_scale_pieces=[32,32,32,1,1,1,8,64,64,64,1,1],
    adversarial=True, include_catch=True, log=True, seed=int(sys.argv[3]) if len(sys.argv) > 3 else 0, core_subspace_dim=0)
h = hashlib.sha256()
for k in ("rule", "best_rule"):
    for leaf in jax.tree.leaves(snap[k]): h.update(np.asarray(leaf).tobytes())
res = {"hist": [float(x) for x in info.get("hist", [])], "best": float(info["best"]), "sha": h.hexdigest()}
print("RESULT", res, flush=True); pickle.dump(res, open(out, "wb"))
