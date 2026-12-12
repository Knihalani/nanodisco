"""Round-5 pixel-inclusive discovery wave: seeds from keyema gen-20 (best validated).
adds gymnax MinAtar training terms (Freeway + Breakout train; Asterix + SpaceInvaders
held out for validation-only anti-overfitting measurement).  KEY_EMA centered keys,
core subspace 64, adversarial, std+hidim+catch+pixel mixture."""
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

src_ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/keyema_wave_gen20_final.pkl"
d = pickle.load(open(src_ckpt, "rb"))
rule = dict(d.get("best_rule") or d["rule"])
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=4, pop=24, iters=60, inner_steps=150,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True, seed=444,
    groups=groups, core_subspace_dim=0,
    pixel_envs=("Freeway-MinAtar", "Breakout-MinAtar"), pixel_inner_steps=60,
    out_path="checkpoints/pixelsub_wave.pkl", time_limit=3.5*3600)
print("PIXELSUB WAVE DONE", info["best"], "seconds", info["seconds"], flush=True)
