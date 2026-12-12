"""Joint uniform-mixture wave: catch at fixed uniform weight (no adversarial concentration),
from adv3_best — target: keep wave3 MDP gains, restore catch onset."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import rule_episodic
from nanodisco.discovery.blackbox_groups import cma_refine_groups

d = pickle.load(open("checkpoints/adv3_best.pkl", "rb"))
rule = dict(d["rule"])
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=6, pop=24, iters=50, inner_steps=150,
    pi_scale_pieces=pi_scale_pieces, adversarial=False, include_catch=True, log=True, seed=4242,
    out_path="checkpoints/joint_wave.pkl", time_limit=1.35*3600)
print("JOINT WAVE DONE", info["best"], "seconds", info["seconds"], flush=True)
