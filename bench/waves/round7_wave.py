"""Round-7: confidence-attenuated target discovery. Seeds round-6 coresub2 output,
expands pi_gain with zero-filled contrast-stat input rows (init-neutral, verified),
continues gentle substrate shaping. The stats give the gain direct access to value
contrast + retrieval confidence so discovery can learn saturation-attenuated targets
(hole-5 fix)."""
import sys, pickle, os
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups

src_ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/coresub2_wave.pkl"
d = pickle.load(open(src_ckpt, "rb"))
rule = dict(d.get("best_rule") or d["rule"])
w = rule["pi_gain"]["w"]
if w.shape[0] < 37:  # rank(32) + 1 clk + 4 stats
    neww = jnp.zeros((w.shape[0] + 4, w.shape[1]), dtype=w.dtype).at[:w.shape[0]].set(w)
    rule["pi_gain"] = {"w": neww, "b": rule["pi_gain"]["b"]}
    print("pi_gain expanded", w.shape, "->", neww.shape, flush=True)
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=6, pop=24, iters=60, inner_steps=150,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True, seed=555,
    groups=groups, core_subspace_dim=64, core_scale=0.1,
    out_path="checkpoints/round7_wave.pkl", time_limit=2.5*3600)
print("ROUND7 WAVE DONE", info["best"], "seconds", info["seconds"], flush=True)
