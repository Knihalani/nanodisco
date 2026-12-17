"""Round-12 discovery wave: the decided recipe (reports/decisions.md).

  python bench/waves/round12_wave.py [START.pkl] [OUT.pkl]

START defaults to the shipped artifact artifacts/nanodisco_rule_v11exp.pkl (any wave
checkpoint or artifact with rule/best_rule works).  Recipe (NANODISCO_RECIPE):

  new (default) -- the decided recipe:
    * M1 objective: late_mode "min", term_norm "z", family_rotation, per-scenario agent
      init, scale-invariant adversarial weights; Catch NOT in the ranking (catch carries
      94-100% of the legacy ranking variance; P1b/M1 selection validity ~0 -> 0.34).
    * adversarial=True over all groups incl. hidim (the only lever with a measured hidim
      gain, R32), core_subspace_dim=0, sigma0 legacy 0.08 (0.15 waits for a >=5-seed check).
    * CE planner on during discovery at fixed alpha=3, ce_alpha NOT trained (R33/R34:
      co-adaptation -1.7 pp all-7, every seed negative; raw ce_alpha random-walks), with the
      warm-started 2-sweep VI to cut its per-generation cost (+24% -> +6%, log §35).
      The CE record is written into the rule, so deployment switches CE on itself.
    * batch_val_evals on GPU (center + elite guard evals in one program; rounding-level).
  plus -- new, and the rule learns how much to trust the planner (the "ce_gate" leaf, a
    zero-initialised head key; zero = the ungated planner exactly, bench/test_ce_gate.py), and
    hidim gets 2x ranking scenarios per generation (R32: its per-term signal is the weakest of
    any group).  Not yet adopted: an arm of the step-5 A/B.
  old -- the round-11 objective on the same sizes/seed (catch ranked, legacy objective,
    CE off): the control arm for the recipe A/B (step 5).

Sizes (NANODISCO_FIDELITY JSON overrides any kwarg, as in round11_wave.py):
batch 24, scen 6, pop 24, iters 100, K150, time_limit 5400 s.
"""
import json
import os
import pickle
import sys

RECIPE = os.environ.get("NANODISCO_RECIPE", "new")
assert RECIPE in ("new", "plus", "old"), RECIPE
if RECIPE in ("new", "plus"):
  # CE constants are module constants read at import: set them before importing the rule.
  # ND_CE_FAST=1: same cluster ids as the default planner, Q equal up to float rounding (log §68);
  # on the T4 it removes ~80% of the CE cost per discovery generation (36.2-38.0 -> 28.9-29.1 s, log §69).
  for k, v in (("ND_CE_PLAN", "1"), ("ND_CE_ALPHA", "3"), ("ND_CE_WARM", "1"), ("ND_CE_SWEEPS", "2"),
               ("ND_CE_FAST", "1")):
    os.environ.setdefault(k, v)
else:
  os.environ.setdefault("ND_CE_PLAN", "0")

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import nanodisco.compilecache as _cc
_cc.enable()
import jax
from nanodisco import rule_episodic
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups

src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "artifacts/nanodisco_rule_v11exp.pkl")
out = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("NANODISCO_OUT", f"checkpoints/round12_{RECIPE}.pkl")
d = pickle.load(open(src, "rb"))
want_ce = rule_episodic.CE_PLAN
rule_episodic.apply_artifact_arch(d)
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
# a start rule with its own CE record would override the recipe's CE choice: refuse rather than mix
assert rule_episodic.CE_PLAN == want_ce, ("start rule's CE record conflicts with the recipe", RECIPE)
rule = dict(d.get("best_rule") or d["rule"])
rule.pop("ce_alpha", None)  # alpha is fixed (ND_CE_ALPHA), never a trained leaf

pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
groups = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
families = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")
on_gpu = jax.default_backend() == "gpu"

kw = dict(batch=24, scen_per_group=6, pop=24, iters=100, inner_steps=150,
          pi_scale_pieces=pi_scale_pieces, adversarial=True, log=True, seed=1414, groups=groups,
          core_subspace_dim=0, families=families, out_path=out, time_limit=5400,
          batch_val_evals=on_gpu)
if RECIPE in ("new", "plus"):
  kw.update(include_catch=False, late_mode="min", term_norm="z", family_rotation=True,
            agent_init="per_scenario", adv_scale_invariant=True)
else:
  kw.update(include_catch=True)
kw.update(json.loads(os.environ.get("NANODISCO_FIDELITY", "") or "{}"))
if RECIPE == "plus":  # after the overrides, so hidim's 2x follows an overridden scen_per_group
  from nanodisco.discovery.blackbox_cma import HEAD_KEYS
  kw.setdefault("train_keys", tuple(HEAD_KEYS) + ("ce_gate",))
  kw.setdefault("train_scen_per_group", {"hidim": 2 * kw["scen_per_group"]})
print("ROUND12", RECIPE, "start", src, "out", out, "ce", rule_episodic.CE_PLAN,
      {k: v for k, v in kw.items() if k not in ("groups", "pi_scale_pieces")}, flush=True)
snap, info = cma_refine_groups(rule_episodic, rule, {"value_dim": 64, "slots": 1024}, **kw)
rec = {k: snap["rule"][k] for k in snap["rule"] if str(k).startswith("_ce")}
assert "ce_alpha" not in snap["rule"]
print("ROUND12 WAVE DONE", RECIPE, info["best"], "seconds", info["seconds"], "ce_record", rec, flush=True)
