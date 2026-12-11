import sys, pickle, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import rule_episodic
from nanodisco.discovery.blackbox_groups import cma_refine_groups

d = pickle.load(open("artifacts/nanodisco_rule_v1.pkl", "rb"))
rp = d["rule"]
t0 = time.time()
res, hist = cma_refine_groups(
    rule_episodic, rp, {"value_dim": 64, "slots": 512},
    batch=8, scen_per_group=2, pop=8, iters=2, inner_steps=20,
    pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1],
    out_path=None)
print("smoke ok", time.time() - t0, hist["best"])
