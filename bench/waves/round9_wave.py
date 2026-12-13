"""Round-9 combined: confidence-attenuated gain (hole 5) + needle/chain mixture (hole 6)
+ continued gentle substrate shaping (hole zero), seeded from proven v4 (keyema gen20).
Per-axis validation keeps mechanism attribution clean: needle regret measures the mixture
mechanism; catch/pixel stability measures the gain mechanism; MDP/hidim cells measure the
substrate. Adversarial weighting balances pressure autonomously."""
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
w = rule["pi_gain"]["w"]
if w.shape[0] < 37:
    neww = jnp.zeros((w.shape[0] + (37 - w.shape[0]), w.shape[1]), dtype=w.dtype).at[:w.shape[0]].set(w)
    rule["pi_gain"] = {"w": neww, "b": rule["pi_gain"]["b"]}
    print("pi_gain expanded", tuple(w.shape), "->", tuple(neww.shape), flush=True)
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
families = ("det", "stoch", "noisy", "sparse", "sparse_noisy", "det_dense", "chain", "chain_hard")
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=6, pop=24, iters=100, inner_steps=150,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True, seed=999,
    groups=groups, core_subspace_dim=64, core_scale=0.1, families=families,
    out_path="checkpoints/round9_wave.pkl", time_limit=3.5*3600)
print("ROUND9 WAVE DONE", info["best"], "seconds", info["seconds"], flush=True)
