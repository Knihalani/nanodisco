"""Wave 3: catch-inclusive breadth polish, warm from wave-2."""
import sys, pickle, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco import rule_episodic
from nanodisco.discovery.blackbox_groups import cma_refine_groups

ck = pickle.load(open("artifacts/cma_v34wave2_ckpt.pkl", "rb"))
rp = dict(ck.get("best_rule", ck.get("rule")))
t0 = time.time()
res, hist = cma_refine_groups(
    rule_episodic, rp, {"value_dim": 64, "slots": 1024},
    batch=16, scen_per_group=5, pop=20, iters=80, inner_steps=50,
    rotate_every=3, include_catch=True,
    pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1],
    time_limit=4800,
    out_path="artifacts/cma_v35wave3_ckpt.pkl")
print("done", time.time() - t0, "best", hist["best"])
