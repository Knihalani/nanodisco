"""Constrained phased discovery: optimize small parameter groups in sequence,
each converging in tens of generations, instead of joint high-dimensional search.
Evidence from rounds 6-10: joint 262-326 dim CMA trades axes and never settles;
dimensional focus is the pivot. Phases:
  A: pi_gain + assoc_temp (contrast-attenuation pathway) — the inversion mechanism
  B: write_gate + assoc_decay (memory write modulation)
  C: pi_out + pi_mem + lr_scale (output polish)
Each phase seeds the previous phase's output. Head-only (no core subspace)."""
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

src_ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/round11_wave.pkl"
d = pickle.load(open(src_ckpt, "rb"))
rule = dict(d.get("best_rule") or d["rule"])
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
families = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")

PHASES = [
    ("A_gain", ["pi_gain", "assoc_temp"], 30),
    ("B_gate", ["write_gate", "assoc_decay"], 20),
    ("C_out", ["pi_out", "pi_mem", "lr_scale"], 25),
]
for tag, keys, iters in PHASES:
    print(f"PHASE {tag}: training {keys} for {iters} gens", flush=True)
    snap, info = cma_refine_groups(
        rule_episodic, rule, {"value_dim": 64, "slots": 1024},
        batch=24, scen_per_group=4, pop=20, iters=iters, inner_steps=150,
        pi_scale_pieces=pi_scale_pieces, adversarial=True, include_catch=True, log=True,
        seed=2000 + len(keys), groups=groups, core_subspace_dim=0, families=families,
        train_keys=keys,
        out_path=f"checkpoints/constrained_{tag}.pkl", time_limit=3200)
    rule = dict(snap.get("best_rule") or snap["rule"])
    print(f"PHASE {tag} DONE best {info['best']}", flush=True)
pickle.dump({"rule": rule, "best_rule": rule, "memconfig": {"value_dim": 64, "slots": 1024}},
            open("checkpoints/constrained_final.pkl", "wb"))
print("CONSTRAINED WAVE DONE", flush=True)
