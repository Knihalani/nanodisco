"""The large heterogeneous-environment discovery run."""
import sys, pickle, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import rule_episodic
from nanodisco.discovery.blackbox_groups import cma_refine_groups

d = pickle.load(open("artifacts/nanodisco_rule_v1.pkl", "rb"))
rp = d["rule"]
t0 = time.time()
res, hist = cma_refine_groups(
    rule_episodic, rp, {"value_dim": 64, "slots": 512},
    batch=24, scen_per_group=6, pop=24, iters=100, inner_steps=50,
    rotate_every=3,
    pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1],
    time_limit=5400,
    out_path="artifacts/cma_v33groups_ckpt.pkl")
print("done", time.time() - t0, "best", hist["best"])
