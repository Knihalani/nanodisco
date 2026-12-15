"""Checks for rule_episodic.apply_artifact_arch CE auto-enable (R33 follow-up).

No tracing or compute: only module state and ND_* env bookkeeping.
  python bench/check_ce_auto.py            -> prints PASS/FAIL per case, exit 1 on any FAIL
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for k in ("ND_CE_PLAN", "ND_CE_AUTO", "ND_CONTRAST_DIR", "ND_DIRSCALE"):
  os.environ.pop(k, None)
from nanodisco import rule_episodic as R  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILS = []


def check(name, cond):
  print(("PASS " if cond else "FAIL ") + name)
  if not cond:
    FAILS.append(name)


def consts():
  return {k: getattr(R, k) for k in R._CE_CONSTS}


base = consts()
base_cd = R.CONTRAST_DIR
v2 = pickle.load(open(os.path.join(ROOT, "artifacts/nanodisco_rule_v2.pkl"), "rb"))
v11 = pickle.load(open(os.path.join(ROOT, "artifacts/nanodisco_rule_v11exp.pkl"), "rb"))

# 1. pre-R33 artifacts leave CE untouched
R.apply_artifact_arch(v2)
check("v2: CE constants unchanged", consts() == base and "ND_CE_PLAN" not in os.environ)
R.apply_artifact_arch(v11)
check("v11exp: CE constants unchanged", consts() == base and "ND_CE_PLAN" not in os.environ)
check("v11exp: contrast_dir still applied", R.CONTRAST_DIR is True or not v11.get("meta", {}).get("contrast_dir"))

# 2. trained ce_alpha leaf -> CE on, then reset by the next artifact
art_a = {"rule": dict(v2["rule"]) | {"ce_alpha": 1.2}, "meta": {}}
R.apply_artifact_arch(art_a)
check("ce_alpha leaf: CE_PLAN on", R.CE_PLAN is True and os.environ.get("ND_CE_PLAN") == "1")
check("ce_alpha leaf: other constants unchanged",
      {k: v for k, v in consts().items() if k != "CE_PLAN"} == {k: v for k, v in base.items() if k != "CE_PLAN"})
R.apply_artifact_arch(v2)
check("next artifact restores CE off", consts() == base and "ND_CE_PLAN" not in os.environ)
check("contrast_dir restored", R.CONTRAST_DIR == base_cd)

# 3. lineage meta with CE_PLAN True restores recorded constants
art_m = {"rule": dict(v2["rule"]),
         "meta": {"flags": {"module": {"CE_PLAN": True, "CE_SLOTS": 256, "CE_THETA": 0.85, "CE_H": 0,
                                       "CE_SWEEPS": 10, "CE_ALPHA": 1.0}}}}
R.apply_artifact_arch(art_m)
check("meta CE_PLAN: constants restored",
      (R.CE_PLAN, R.CE_SLOTS, R.CE_THETA, R.CE_SWEEPS, R.CE_ALPHA) == (True, 256, 0.85, 10, 1.0)
      and isinstance(R.CE_SLOTS, int))
R.apply_artifact_arch(v2)
check("meta CE_PLAN: reset afterwards", consts() == base and "ND_CE_PLAN" not in os.environ)

# 4. meta with CE_PLAN False (CE-off discovery) leaves CE off
R.apply_artifact_arch({"rule": dict(v2["rule"]), "meta": {"flags": {"module": {"CE_PLAN": False, "CE_SLOTS": 7}}}})
check("meta CE_PLAN False: untouched", consts() == base)

# 5. ND_CE_AUTO=0 opts out
os.environ["ND_CE_AUTO"] = "0"
R.apply_artifact_arch(art_a)
check("ND_CE_AUTO=0: CE stays off", consts() == base and "ND_CE_PLAN" not in os.environ)
os.environ.pop("ND_CE_AUTO")
R.apply_artifact_arch(v2)

# 6. a caller that switched CE on before any apply keeps it after a CE artifact is replaced
R.CE_PLAN = True
os.environ["ND_CE_PLAN"] = "1"
R.apply_artifact_arch(art_m)
R.apply_artifact_arch(v2)
check("caller-set CE_PLAN preserved", R.CE_PLAN is True and os.environ.get("ND_CE_PLAN") == "1"
      and R.CE_SLOTS == base["CE_SLOTS"])
R.CE_PLAN = base["CE_PLAN"]
os.environ.pop("ND_CE_PLAN")

print("ALL PASS" if not FAILS else "FAILED: %s" % FAILS)
sys.exit(1 if FAILS else 0)
