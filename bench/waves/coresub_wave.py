"""Core-substrate random-subspace discovery wave — the hole-zero attack.

The bootstrap trains the rule substrate for statistic exposure, not regret;
discovery has so far shaped only 242 head params of 64,792.  This wave explores
the bulk-weight space end-to-end through a fixed random projection (z dim 64)
while continuing head polish, seeded from the KEY_EMA gen-20 artifact lineage.
Mixture: standard + highdim + catch, adversarial."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups

d = pickle.load(open("checkpoints/keyema_wave_gen20_final.pkl", "rb"))
rule = dict(d.get("best_rule") or d["rule"])
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=6, pop=24, iters=60, inner_steps=150,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True, seed=555,
    groups=groups, core_subspace_dim=64,
    out_path="checkpoints/coresub_wave.pkl", time_limit=3.0*3600)
print("CORESUB WAVE DONE", info["best"], "seconds", info["seconds"], flush=True)
