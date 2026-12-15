"""Round-11: contrast-sensitive target direction (the inversion amplifier removed
architecturally) + needle curriculum, head-only discovery."""
import sys, os, json, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups

src_ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/round10_wave.pkl"
d = pickle.load(open(src_ckpt, "rb"))
rule = dict(d.get("best_rule") or d["rule"])
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
families = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")
# Optional cma_refine_groups kwargs as JSON (objective / fidelity flags, see
# cma_refine_groups), e.g. the P1b objective combo without catch in the ranking:
#   NANODISCO_FIDELITY='{"late_mode": "min", "term_norm": "z", "family_rotation": true,
#                        "agent_init": "per_scenario", "adv_scale_invariant": true, "include_catch": false}'
# "include_catch" (default true, the round-11 setting) and the base_kw sizes
# override the script's values; every other key is passed through.
# Unset/empty = the original round-11 configuration.
fid = json.loads(os.environ.get("NANODISCO_FIDELITY", "") or "{}")
base_kw = dict(batch=24, scen_per_group=6, pop=24, iters=100, inner_steps=150)
base_kw.update({k: fid.pop(k) for k in list(fid) if k in base_kw or k == "rotate_every"})
include_catch = bool(fid.pop("include_catch", True))
kw = dict(base_kw, pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=include_catch, log=True,
          seed=1313, groups=groups, core_subspace_dim=0, families=families,
          out_path=os.environ.get("NANODISCO_OUT", "checkpoints/round11_wave.pkl"), time_limit=5400)
kw.update(fid)  # FIDELITY keys override the script's values (no duplicate-keyword TypeError)
snap, info = cma_refine_groups(rule_episodic, rule, {"value_dim": 64, "slots": 1024}, **kw)
print("ROUND11 WAVE DONE", info["best"], "seconds", info["seconds"], flush=True)
