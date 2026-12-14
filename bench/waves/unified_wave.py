"""Unified final wave: memory-protection + arcade + exploration-control envs in one
mixture, per-env exposure horizons.  Heads + nov_gain polish over the overnight substrate.
The exploration envs (DeepSea/MountainCar/Acrobot) enter the training distribution for
the first time — novelty mechanism gets direct shaping signal on the exact failure mode."""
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

src_ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/overnight_final.pkl"
d = pickle.load(open(src_ckpt, "rb"))
rule = dict(d.get("best_rule") or d["rule"])
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
families = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")
HEADS = ["pi_out", "pi_mem", "lr_scale", "pi_gain", "assoc_temp", "write_gate", "assoc_decay"]
PIX = ("MemoryChain-bsuite", "Breakout-MinAtar", "SpaceInvaders-MinAtar",
       "DeepSea-bsuite", "MountainCar-v0", "Acrobot-v1")
PSTEPS = {"MemoryChain-bsuite": 200, "Breakout-MinAtar": 120, "SpaceInvaders-MinAtar": 120,
          "DeepSea-bsuite": 120, "MountainCar-v0": 120, "Acrobot-v1": 120}
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=4, pop=16, iters=40, inner_steps=120,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True,
    seed=7000, groups=groups, core_subspace_dim=0, families=families,
    train_keys=HEADS + ["nov_gain"],
    pixel_envs=PIX, pixel_inner_steps=PSTEPS,
    out_path="checkpoints/unified_wave.pkl", time_limit=10800)
print("UNIFIED WAVE DONE best", info["best"], flush=True)
