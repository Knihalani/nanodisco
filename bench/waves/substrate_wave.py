"""Substrate phased discovery: shape every substrate parameter group end-to-end
in sequence via per-group random-subspace projection (hole-zero attack), seeded
from v7. Method: constrained discovery — small dimensional focus per phase,
each converging in tens of generations, no joint axis-trading."""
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

src_ckpt = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v7.pkl"
d = pickle.load(open(src_ckpt, "rb"))
rule = dict(d.get("best_rule") or d["rule"])
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
families = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")

PHASES = [
    ("S1_val",  ["val_in"], 48, 42, 3000),
    ("S2_piin", ["pi_in", "in"], 40, 36, 2700),
    ("S3_memwrite", ["key_in", "write", "gate"], 48, 40, 3000),
    ("S4_mix",  ["mix_u", "mix_v", "mem_mod", "mem_in", "mem_rec", "val_read"], 40, 36, 2700),
]
HEADS = ["pi_out", "pi_mem", "lr_scale", "pi_gain", "assoc_temp", "write_gate", "assoc_decay"]
for tag, keys, dim, iters, tlimit in PHASES:
    print(f"PHASE {tag}: substrate {keys} dim {dim} for up to {iters} gens", flush=True)
    snap, info = cma_refine_groups(
        rule_episodic, rule, {"value_dim": 64, "slots": 1024},
        batch=24, scen_per_group=4, pop=16, iters=iters, inner_steps=120,
        pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True,
        seed=3000 + dim, groups=groups, core_subspace_dim=dim, core_scale=0.1,
        core_keys_subset=keys, families=families, train_keys=[],
        out_path=f"checkpoints/substrate_{tag}.pkl", time_limit=tlimit)
    rule = dict(snap.get("best_rule") or snap["rule"])
    print(f"PHASE {tag} DONE best {info['best']}", flush=True)
# final head re-polish on the shifted substrate
print("PHASE S5_heads: re-polish on shifted substrate", flush=True)
snap, info = cma_refine_groups(
    rule_episodic, rule, {"value_dim": 64, "slots": 1024},
    batch=24, scen_per_group=4, pop=16, iters=24, inner_steps=120,
    pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True,
    seed=3101, groups=groups, core_subspace_dim=0, families=families,
    train_keys=HEADS,
    out_path="checkpoints/substrate_S5_heads.pkl", time_limit=1800)
rule = dict(snap.get("best_rule") or snap["rule"])
print("PHASE S5_heads DONE best", info["best"], flush=True)
pickle.dump({"rule": rule, "best_rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}},
            open("checkpoints/substrate_final.pkl", "wb"))
print("SUBSTRATE WAVE DONE", flush=True)
