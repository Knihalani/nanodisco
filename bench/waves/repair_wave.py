"""Repair wave seeded from T2 composition (v7 heads on overnight substrate):
memorychain-dominant long-exposure fitness keeps inversion suppression visible to
selection while heads polish repairs the seed0 no-learn failure."""
import sys, pickle, os
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = os.environ.get("ND_CONTRAST_DIR", "1") == "1"
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups

src_ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/T2_composed.pkl"
d = pickle.load(open(src_ckpt, "rb"))
rule = dict(d.get("rule") or d.get("best_rule"))
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
families = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")
HEADS = ["pi_out", "pi_mem", "lr_scale", "pi_gain", "assoc_temp", "write_gate", "assoc_decay"]
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=4, pop=16, iters=30, inner_steps=120,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True,
    seed=9000, groups=groups, core_subspace_dim=0, families=families,
    train_keys=HEADS + ["nov_gain"],
    pixel_envs=("MemoryChain-bsuite", "MemoryChain-bsuite#2", "Breakout-MinAtar", "Catch-bsuite"),
    pixel_inner_steps={"MemoryChain-bsuite": 200, "Breakout-MinAtar": 120, "Catch-bsuite": 120},
    out_path="checkpoints/repair_wave.pkl", time_limit=5100)
print("REPAIR WAVE DONE best", info["best"], flush=True)
