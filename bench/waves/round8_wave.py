"""Round-8: sparse-exploration credit assignment. Seeds round-7 output, extends the
training mixture with procedural chain/needle families (delayed reward at the end of
rewardless precise action sequences — the structure MountainCar/DeepSea/Acrobot share,
absent from all prior training). Drops pixel groups (round-5 negative) so generation
cost falls ~2.5x and iterations focus on the credit-assignment hole."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups

src_ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/round7_wave.pkl"
d = pickle.load(open(src_ckpt, "rb"))
rule = dict(d.get("best_rule") or d["rule"])
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
families = ("det", "stoch", "noisy", "sparse", "sparse_noisy", "det_dense", "chain", "chain_hard")
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=6, pop=24, iters=100, inner_steps=150,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True, seed=777,
    groups=groups, core_subspace_dim=64, core_scale=0.1, families=families,
    out_path="checkpoints/round8_wave.pkl", time_limit=2*3600)
print("ROUND8 WAVE DONE", info["best"], "seconds", info["seconds"], flush=True)
