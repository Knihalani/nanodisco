"""Wave 6: horizon-matched (K150) strict breadth polish, warm from v2.

v33/v34 polished at K50 but deploy at K150-300 — the strict late-curve fitness
never saw actual deployment horizons. This wave fixes the mismatch.
"""
import sys, pickle, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import rule_episodic
from nanodisco.discovery.blackbox_groups import cma_refine_groups

d = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
rp = d["rule"]
t0 = time.time()
res, hist = cma_refine_groups(
    rule_episodic, rp, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=4, pop=16, iters=50, inner_steps=150,
    rotate_every=3,
    pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1],
    time_limit=9000,
    out_path="artifacts/cma_v38k150_ckpt.pkl")
print("done", time.time() - t0, "best", hist["best"])
