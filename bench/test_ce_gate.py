"""The learned CE trust gate (rule leaf "ce_gate"): zero weights reproduce the ungated planner
bit for bit; non-zero weights change the inner-learning curve; discovery trains it as a head key.

  python bench/test_ce_gate.py
"""
import os
import sys

os.environ["ND_CE_PLAN"] = "1"
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "bench"))
import pickle

import numpy as np
import jax
import jax.numpy as jnp

from nanodisco import rule_episodic as RE
import validation_server as vs
from nanodisco.discovery.evaluate import eval_discovered

art = pickle.load(open(os.path.join(_ROOT, "artifacts/nanodisco_rule_v11exp.pkl"), "rb"))
RE.apply_artifact_arch(art)
vs.set_flags(key_ema=1, iter_reads=1)
rule = dict(art.get("best_rule") or art["rule"])
assert RE.CE_PLAN


def curve(r, group="base16", family="stoch", K=40):
  gi = vs.AUDIT_GROUPS.index(group)
  e, q, v, ag, s = vs.make_unit(group, gi, family, vs.AUDIT_FAMILIES.index(family), 0, 24)
  e = dict(e); e["reward_noise"] = float(e["reward_noise"])
  mem = RE.initial_memory(12, 24, value_dim=64, slots=1024)
  mem = RE.ce_extend_memory(mem, 24, ag, vs._GCFG[group]["num_actions"])
  vals, _ = eval_discovered(r, mem, ag, e, q, v, RE, inner_steps=K, seed=s)
  return np.asarray(vals)


base = curve(rule)
zero = curve(rule | {"ce_gate": jnp.zeros((RE.CE_GATE_DIM,), jnp.float32)})
d0 = float(np.nanmax(np.abs(base - zero)))
print("zero gate vs ungated: max |diff|", d0, flush=True)
# CPU: bitwise identical.  GPU: XLA fuses the extra (x * 1.0) differently, so
# the result is identical only up to fp32 rounding (5.96e-8 seen on a T4).
_tol = 0.0 if jax.default_backend() == "cpu" else 1e-6
assert d0 <= _tol, (d0, _tol)
w = jnp.asarray([-2.0, 0.0, 0.0, 0.0, 0.0], jnp.float32)   # factor 2*sigmoid(-2) = 0.24 everywhere
low = curve(rule | {"ce_gate": w})
d1 = float(np.nanmax(np.abs(base - low)))
print("gate -2 bias vs ungated: max |diff|", d1, flush=True)
assert d1 > 0.0

# discovery: the gate is a trainable head key with a zero start (tiny run, CPU)
from nanodisco.envgroups import GROUP_CONFIGS
from nanodisco.discovery.blackbox_groups import cma_refine_groups
from nanodisco.discovery.blackbox_cma import HEAD_KEYS
g = [x for x in GROUP_CONFIGS if x["name"] == "base16"]
snap, info = cma_refine_groups(RE, rule, {"value_dim": 64, "slots": 1024}, batch=4, scen_per_group=1, pop=4,
                               iters=2, inner_steps=10, groups=g, log=False, seed=0,
                               pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1],
                               train_keys=tuple(HEAD_KEYS) + ("ce_gate",))
gw = np.asarray(snap["rule"]["ce_gate"])
print("trained ce_gate", gw, flush=True)
assert gw.shape == (RE.CE_GATE_DIM,) and np.all(np.isfinite(gw))
print("CE GATE TEST PASS", flush=True)
