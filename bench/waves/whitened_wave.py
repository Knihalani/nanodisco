"""Whitened-keys discovery wave: batch-centered key pathway + high-dimensional
concentrated-observation groups in the mixture.  Deep fix for the pixel key-collapse
mechanism — discovery learns memory usage under concentration-inducing input
geometry generically (fresh random embeddings per instance, nothing game-specific).
Seeded from the v3 artifact rule."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups

d = pickle.load(open("artifacts/nanodisco_rule_v3_adv.pkl", "rb"))
rule = dict(d["rule"])
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=6, pop=24, iters=60, inner_steps=150,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=False, log=True, seed=777,
    groups=groups,
    out_path="checkpoints/whitened_wave.pkl", time_limit=3.0*3600)
print("WHITENED WAVE DONE", info["best"], "seconds", info["seconds"], flush=True)
