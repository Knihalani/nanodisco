"""Overnight wave: novelty/exploration integration + inversion-protected constrained discovery.
MemoryChain-bsuite in the fitness mixture (via pixel term) makes inversion visible to selection —
no phase can trade the memory axis away without fitness cost. nov_gain trained as a scalar head.
Each phase seeds the previous; substrate re-shaped under the protected fitness landscape."""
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

src_ckpt = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v8r.pkl"
d = pickle.load(open(src_ckpt, "rb"))
rule = dict(d.get("best_rule") or d["rule"])
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
families = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")
PROT = ("MemoryChain-bsuite",)
HEADS = ["pi_out", "pi_mem", "lr_scale", "pi_gain", "assoc_temp", "write_gate", "assoc_decay"]

PHASES = [
    # tag, train_keys, core_keys, core_dim, iters, tlimit
    ("N1_explore", ["nov_gain", "pi_gain", "assoc_temp", "write_gate", "assoc_decay"], None, 0, 24, 2700),
    ("N2_val", [], ["val_in"], 48, 30, 2700),
    ("N3_piin", [], ["pi_in", "in"], 40, 26, 2400),
    ("N4_memwrite", [], ["key_in", "write", "gate"], 48, 30, 2700),
    ("N5_mix", [], ["mix_u", "mix_v", "mem_mod", "mem_in", "mem_rec", "val_read"], 40, 26, 2400),
    ("N6_heads", HEADS + ["nov_gain"], None, 0, 22, 2100),
]
for tag, tkeys, ckeys, cdim, iters, tlimit in PHASES:
    print(f"PHASE {tag}: heads {tkeys} core {ckeys} dim {cdim}", flush=True)
    snap, info = cma_refine_groups(
        rule_episodic, rule, {"value_dim": 64, "slots": 1024},
        batch=24, scen_per_group=4, pop=16, iters=iters, inner_steps=120,
        pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True,
        seed=5000 + cdim + len(tkeys), groups=groups, core_subspace_dim=cdim, core_scale=0.1,
        core_keys_subset=ckeys, families=families, train_keys=tkeys,
        pixel_envs=PROT, pixel_inner_steps=150,
        out_path=f"checkpoints/overnight_{tag}.pkl", time_limit=tlimit)
    rule = dict(snap.get("best_rule") or snap["rule"])
    print(f"PHASE {tag} DONE best {info['best']}", flush=True)
pickle.dump({"rule": rule, "best_rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}},
            open("checkpoints/overnight_final.pkl", "wb"))
print("OVERNIGHT WAVE DONE", flush=True)
