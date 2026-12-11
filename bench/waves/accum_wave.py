"""Accumulating-write discovery wave: starts from adv_wave best (or v2), with
ACCUM_WRITE enabled and the two accum scalars added to the blackbox head subspace."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax.numpy as jnp
from nanodisco import rule_episodic

rule_episodic.ACCUM_WRITE = True  # before any tracing

import nanodisco.discovery.blackbox_groups as bg
bg.HEAD_KEYS = tuple(bg.HEAD_KEYS) + ("accum_theta", "accum_rate")
from nanodisco.discovery.blackbox_groups import cma_refine_groups

import os
base_path = "checkpoints/adv_wave.pkl" if os.path.exists("checkpoints/adv_wave.pkl") else "artifacts/nanodisco_rule_v2.pkl"
d = pickle.load(open(base_path, "rb"))
rule = dict(d.get("best_rule", d["rule"]))
rule["accum_theta"] = jnp.array(1.5, dtype=jnp.float32)
rule["accum_rate"] = jnp.array(-4.0, dtype=jnp.float32)
print("starting from", base_path, flush=True)

pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=6, pop=24, iters=60, inner_steps=150,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, log=True, seed=77,
    out_path="checkpoints/accum_wave.pkl", time_limit=3.2*3600)
print("ACCUM WAVE DONE", info["best"], "seconds", info["seconds"], flush=True)
# report final accum param values
br = snap["best_rule"]
print("final accum_theta", float(br["accum_theta"]), "accum_rate", float(br["accum_rate"]), flush=True)
