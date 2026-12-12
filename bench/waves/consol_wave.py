"""Fallback consolidation wave: KEY_EMA centered keys, full mixture (std + hidim + catch),
ITER_READS=1.  Seeds from keyema gen20; purpose is catch repair + further quality gains
without iterative-readout cost."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups

d = pickle.load(open("checkpoints/keyema_wave_gen20_final.pkl", "rb"))
rule = dict(d.get("best_rule") or d["rule"])
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=6, pop=24, iters=60, inner_steps=150,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True, seed=999,
    groups=groups,
    out_path="checkpoints/consol_wave.pkl", time_limit=2.5*3600)
print("CONSOL WAVE DONE", info["best"], "seconds", info["seconds"], flush=True)
