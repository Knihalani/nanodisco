import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco.discovery.blackbox_groups import cma_refine_groups
from nanodisco import rule_episodic

d = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
snap, info = cma_refine_groups(
    rule_episodic, d["rule"], {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=6, pop=24, iters=60, inner_steps=150,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, log=True, seed=42,
    out_path="checkpoints/adv_wave.pkl", time_limit=4.5*3600)
print("WAVE DONE", info["best"], "seconds", info["seconds"])
