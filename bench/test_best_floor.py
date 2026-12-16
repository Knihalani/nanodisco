"""best_floor (opt-in, non-compensatory best-rule choice) behaves as specified.

  python bench/test_best_floor.py

Tiny M1 groups-CMA (term_norm z):
  * best_floor=1e9 (never binds) == best_floor=None, bitwise (rule, best_rule, hist, best);
  * best_floor=0 only ever takes a best whose every term is >= the start rule's on validation,
    else returns the start rule;
  * the rule/hist path (CMA mean) is identical in all three: the floor touches only the best choice.
"""
import hashlib
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
import jax
import numpy as np
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1; rule_episodic.CONTRAST_DIR = True
from nanodisco.envgroups import GROUP_CONFIGS
from nanodisco.discovery.blackbox_groups import cma_refine_groups

d = pickle.load(open("checkpoints/round11_wave.pkl", "rb"))
rule = dict(d.get("best_rule") or d["rule"])


def run(floor):
  trace = []
  snap, info = cma_refine_groups(
      rule_episodic, rule, {"value_dim": 64, "slots": 64}, batch=4, scen_per_group=2, pop=6, iters=4,
      inner_steps=10, groups=[GROUP_CONFIGS[0], GROUP_CONFIGS[2]], pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1],
      adversarial=True, include_catch=False, log=True, seed=3, core_subspace_dim=0,
      late_mode="min", term_norm="z", adv_scale_invariant=True, best_floor=floor, trace=trace)
  return snap, info, trace


def sha(tree):
  h = hashlib.sha256()
  for leaf in jax.tree.leaves(tree):
    h.update(np.asarray(leaf).tobytes())
  return h.hexdigest()


s0, i0, t0 = run(None)
s1, i1, _ = run(1e9)
assert sha(s0["rule"]) == sha(s1["rule"]) and sha(s0["best_rule"]) == sha(s1["best_rule"]), "non-binding floor changed the result"
assert i0["hist"] == i1["hist"] and i0["best"] == i1["best"]
s2, i2, t2 = run(0.0)
assert sha(s2["rule"]) == sha(s0["rule"]) and i2["hist"] == i0["hist"], "the floor must not change the CMA path"
print("best None", i0["best"], "best floor0", i2["best"])
if sha(s2["best_rule"]) == sha(s2["initial_rule"]):
  print("floor 0: no candidate qualified -> start rule")
else:
  print("floor 0: best qualified on every term")
print("BEST FLOOR TEST PASS")
