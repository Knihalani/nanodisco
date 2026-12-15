"""Checks for the CE record on discovered rules and its auto-enable in apply_artifact_arch (R33).

No tracing or compute: only module state, ND_* env bookkeeping and the rule-record helper.
  python bench/check_ce_auto.py            -> prints PASS/FAIL per case, exit 1 on any FAIL
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for k in ("ND_CE_PLAN", "ND_CE_AUTO", "ND_CONTRAST_DIR", "ND_DIRSCALE"):
  os.environ.pop(k, None)
from nanodisco import rule_episodic as R  # noqa: E402
from nanodisco import suite  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILS = []


def check(name, cond):
  print(("PASS " if cond else "FAIL ") + name)
  if not cond:
    FAILS.append(name)


def consts():
  return {k: getattr(R, k) for k in R._CE_CONSTS}


def fresh(art):
  """A new artifact object (apply_artifact_arch treats the same object as already applied)."""
  return dict(art)


base = consts()
base_cd = R.CONTRAST_DIR
v2 = pickle.load(open(os.path.join(ROOT, "artifacts/nanodisco_rule_v2.pkl"), "rb"))
v11 = pickle.load(open(os.path.join(ROOT, "artifacts/nanodisco_rule_v11exp.pkl"), "rb"))
rec_on = {"_ce_plan": True, "_ce_slots": 256, "_ce_theta": 0.85, "_ce_h": 0, "_ce_sweeps": 10, "_ce_alpha0": 1.0,
          "_ce_fast": True, "_ce_warm": True}

# --- ce_rule_static: the record a discovery run writes
bs = {"_contrast_dir": True}
check("record: default CE-free path is identity", R.ce_rule_static(bs, v2["rule"], False) is bs)
on = R.ce_rule_static(bs, v2["rule"], True)
check("record: active run writes _ce_plan + current constants",
      on == {"_contrast_dir": True, "_ce_plan": True, "_ce_slots": R.CE_SLOTS, "_ce_theta": R.CE_THETA,
             "_ce_h": R.CE_H, "_ce_sweeps": R.CE_SWEEPS, "_ce_alpha0": R.CE_ALPHA,
             "_ce_fast": R.CE_FAST, "_ce_warm": R.CE_WARM})
check("record: only python scalars (static in CMA programs)",
      all(isinstance(v, (bool, int, float)) for v in on.values()))
off_child = R.ce_rule_static(dict(rec_on), dict(v2["rule"]) | rec_on, False)
check("record: CE-free child of a CE parent -> _ce_plan False only", off_child == {"_ce_plan": False})
check("record: CE-free child of a ce_alpha parent -> _ce_plan False",
      R.ce_rule_static({}, dict(v2["rule"]) | {"ce_alpha": 1.0}, False) == {"_ce_plan": False})

# --- pre-R33 artifacts leave CE untouched
R.apply_artifact_arch(v2)
check("v2: CE constants unchanged", consts() == base and "ND_CE_PLAN" not in os.environ)
R.apply_artifact_arch(v11)
check("v11exp: CE constants unchanged", consts() == base and "ND_CE_PLAN" not in os.environ)
check("v11exp: contrast_dir applied (rule['_contrast_dir'])",
      v11["rule"].get("_contrast_dir") is True and R.CONTRAST_DIR is True)

# --- a caller's CE choice survives re-applying / alternating pre-R33 artifacts (R31-style A/B)
R.CE_PLAN = True
R.apply_artifact_arch(fresh(v11)); R.apply_artifact_arch(fresh(v2)); R.apply_artifact_arch(fresh(v11))
check("caller CE_PLAN preserved across v11exp/v2 applies", R.CE_PLAN is True)
R.CE_PLAN = base["CE_PLAN"]

# --- rule record on -> CE on with the recorded constants, reset by the next artifact
art_r = {"rule": dict(v2["rule"]) | rec_on, "meta": {}}
R.apply_artifact_arch(art_r)
check("record on: constants restored",
      (R.CE_PLAN, R.CE_SLOTS, R.CE_THETA, R.CE_H, R.CE_SWEEPS, R.CE_ALPHA, R.CE_FAST, R.CE_WARM)
      == (True, 256, 0.85, 0, 10, 1.0, True, True)
      and isinstance(R.CE_SLOTS, int) and os.environ.get("ND_CE_PLAN") == "1")
check("suite cache key sees CE constants", suite._arch_flags()[-1] == (True, 256, 0.85, 0, 10, 1.0, True, True))
R.apply_artifact_arch(art_r)
check("re-applying the same artifact is a no-op", R.CE_SLOTS == 256 and R.CE_PLAN is True)
R.apply_artifact_arch(fresh(v2))
check("next artifact restores CE off", consts() == base and "ND_CE_PLAN" not in os.environ)
check("contrast_dir restored", R.CONTRAST_DIR == base_cd)
check("suite cache key back to defaults", suite._arch_flags()[-1] == tuple(base[k] for k in
      ("CE_PLAN", "CE_SLOTS", "CE_THETA", "CE_H", "CE_SWEEPS", "CE_ALPHA", "CE_FAST", "CE_WARM")))

# --- bare trained ce_alpha leaf (R33-era checkpoint) -> CE on, current constants
art_a = {"rule": dict(v2["rule"]) | {"ce_alpha": 1.2}, "meta": {}}
R.apply_artifact_arch(art_a)
check("ce_alpha leaf: CE_PLAN on, other constants unchanged",
      R.CE_PLAN is True and {k: v for k, v in consts().items() if k != "CE_PLAN"}
      == {k: v for k, v in base.items() if k != "CE_PLAN"})
R.apply_artifact_arch(fresh(v2))

# --- explicit _ce_plan False beats a ce_alpha leaf
R.apply_artifact_arch({"rule": dict(v2["rule"]) | {"ce_alpha": 1.2, "_ce_plan": False}})
check("_ce_plan False: not auto-enabled", consts() == base)

# --- lineage meta alone is not a record (it reflects the process env, not CE memory)
R.apply_artifact_arch({"rule": dict(v2["rule"]), "meta": {"flags": {"module": {"CE_PLAN": True}}}})
check("meta CE_PLAN without a rule record: untouched", consts() == base)

# --- ND_CE_AUTO=0 opts out
os.environ["ND_CE_AUTO"] = "0"
R.apply_artifact_arch(fresh(art_r))
check("ND_CE_AUTO=0: CE stays off", consts() == base and "ND_CE_PLAN" not in os.environ)
os.environ.pop("ND_CE_AUTO")
R.apply_artifact_arch(fresh(v2))

# --- a caller that switched CE on before any apply keeps it after a CE artifact is replaced
R.CE_PLAN = True
os.environ["ND_CE_PLAN"] = "1"
R.apply_artifact_arch(fresh(art_r))
R.apply_artifact_arch(fresh(v2))
check("caller-set CE_PLAN preserved after a CE artifact", R.CE_PLAN is True
      and os.environ.get("ND_CE_PLAN") == "1" and R.CE_SLOTS == base["CE_SLOTS"])
R.CE_PLAN = base["CE_PLAN"]
os.environ.pop("ND_CE_PLAN")

# --- the record survives packaging (package() keeps the rule dict verbatim)
import tempfile  # noqa: E402
from nanodisco.discovery.package import package  # noqa: E402
with tempfile.TemporaryDirectory() as td:
  ck = os.path.join(td, "ck.pkl")
  pickle.dump({"rule": dict(v2["rule"]) | rec_on, "memconfig": {"value_dim": 64, "slots": 512}}, open(ck, "wb"))
  pk = package(ck, os.path.join(td, "art.pkl"))
  check("package keeps the CE record", all(pk["rule"].get(k) == v for k, v in rec_on.items()))

print("ALL PASS" if not FAILS else "FAILED: %s" % FAILS)
sys.exit(1 if FAILS else 0)
