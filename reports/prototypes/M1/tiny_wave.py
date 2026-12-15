# M1 tiny wave: python tiny_wave.py TREE FLAGS_JSON [TAG] -> RESULT hist (hex floats) / best / sha of snapshot rule leaves.
import sys, os, json, pickle, hashlib
tree = sys.argv[1]; flags = json.loads(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else ""
sys.path.insert(0, tree); os.chdir(tree)
import numpy as np, jax
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1; rule_episodic.CONTRAST_DIR = True
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups
d = pickle.load(open("checkpoints/round11_wave.pkl", "rb")); rule = dict(d.get("best_rule") or d["rule"])
groups = [g for g in list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS) if g["name"] in ("fewact", "hidim")]
families = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")
kw = dict(batch=4, scen_per_group=2, pop=8, iters=3, inner_steps=20, rotate_every=1)
kw.update(flags); ic = kw.pop("include_catch", True)
snap, info = cma_refine_groups(rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1], adversarial=True, include_catch=ic,
    log=False, seed=1313, groups=groups, core_subspace_dim=0, families=families, **kw)
h = hashlib.sha256()
for k in ("rule", "best_rule"):
  for leaf in jax.tree.leaves(snap[k]): h.update(np.ascontiguousarray(np.asarray(leaf)).tobytes())
print(f"RESULT {tag} hist={[float(x).hex() for x in info['hist']]} best={float(info['best']).hex()} sha={h.hexdigest()[:16]}")
