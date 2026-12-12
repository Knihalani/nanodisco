"""Iterative-inference readout discovery wave: ITER_READS=2 with random-subspace
CMA over qrefine (48 coefficients, fixed random projection).  Deep fix for the
oracle-inference gap: retrieval refinement lets the rule re-read memory informed
by what the first read found.  Seeded from the KEY_EMA whitened-keys wave output."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.ITER_READS = 2
rule_episodic.KEY_EMA = True
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups

d = pickle.load(open("checkpoints/keyema_wave.pkl", "rb"))
rule = dict(d.get("best_rule") or d["rule"])
if "qrefine" not in rule:
  rule["qrefine"] = {"w": jnp.zeros((129, 64), dtype=jnp.float32), "b": jnp.zeros((64,), dtype=jnp.float32)}
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=6, pop=24, iters=60, inner_steps=150,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True, seed=888,
    groups=groups, qrefine_subspace_dim=48,
    out_path="checkpoints/iterread_wave.pkl", time_limit=3.0*3600)
print("ITERREAD WAVE DONE", info["best"], "seconds", info["seconds"], flush=True)
