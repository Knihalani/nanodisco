"""Parallel iterative-readout wave seeded from v3 (batch-centered keys off — v3 agents).
Produces shaped qrefine_w for later combination with the whitened wave output."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.ITER_READS = 2
from nanodisco.discovery.blackbox_groups import cma_refine_groups

d = pickle.load(open("artifacts/nanodisco_rule_v3_adv.pkl", "rb"))
rule = dict(d["rule"])
rule["qrefine"] = {"w": jnp.zeros((129, 64), dtype=jnp.float32), "b": jnp.zeros((64,), dtype=jnp.float32)}
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=16, scen_per_group=4, pop=16, iters=60, inner_steps=150,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=False, log=True, seed=888,
    qrefine_subspace_dim=48,
    out_path="checkpoints/iterread_par_wave.pkl", time_limit=3.0*3600)
print("ITERREAD PAR WAVE DONE", info["best"], "seconds", info["seconds"], flush=True)
