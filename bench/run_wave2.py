"""Wave 2: warm re-polish of the v33 heterogeneous-trained rule at slots=1024
with the evidential write-gate extension active."""
import sys, pickle, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco import rule_episodic
from nanodisco.core import init_dense
from nanodisco.discovery.blackbox_groups import cma_refine_groups

ck = pickle.load(open("artifacts/cma_v33groups_ckpt.pkl", "rb"))
rp = dict(ck.get("best_rule", ck.get("rule")))
if "write_gate" not in rp:
    wg = init_dense(jax.random.PRNGKey(77), 32 + 4, 1, scale=0.02)
    rp["write_gate"] = {"w": wg["w"], "b": jnp.full((1,), 4.0, dtype=jnp.float32)}
    print("write gate added")
t0 = time.time()
res, hist = cma_refine_groups(
    rule_episodic, rp, {"value_dim": 64, "slots": 1024},
    batch=16, scen_per_group=5, pop=20, iters=80, inner_steps=50,
    rotate_every=3,
    pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1],
    time_limit=5400,
    out_path="artifacts/cma_v34wave2_ckpt.pkl")
print("done", time.time() - t0, "best", hist["best"])
