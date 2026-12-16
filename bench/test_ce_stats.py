"""Checks for the ND_CE_STATS=1 planner variant (rule_episodic.CE_STATS).

  python bench/test_ce_stats.py [--base a7e0efa] [--groups base16,fewact] [--pop 2] [--scen 2] [--batch 24]
                                [--windows 8] [--qtol 5e-3] [--vtol 1e-4]

(i)  default path unchanged: with CE_STATS off, the current rule_episodic and the pre-change file
     (git show BASE:nanodisco/rule_episodic.py, imported as a second module) give the same jaxpr for
     _ce_plan and bitwise-identical qt and memory leaves over chained windows, for discovery (WARM,
     2 sweeps), deployment (20 sweeps), FAST, a finite horizon (CE_H=6) and a ce_gate rule; and
     _ce_initial_memory is identical.
(ii) flag on vs default (both current module): discovery and deployment settings, with and without a
     (nonzero) ce_gate leaf, plus FAST+STATS vs FAST, the scan (UNROLL=0) form and CE_H=6:
     max |diff| of qt (every window) and every memory leaf, bitwise equality of the cluster ids cids
     (captured through the CE_DIAG host callback, which both paths call with the same cids), and
     ce_tot == ce_n.sum(-1) exactly.  Inputs: per-lane random-MDP trajectories through the group's
     real agent key function (as bench/ce_microbench.py), with extra random mid-window terminals so
     the live mask has zeros, chained through memory over --windows windows.
Exit status 1 on any failure.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from nanodisco import rule_episodic as RE  # noqa: E402
from nanodisco import agent as compact_agent  # noqa: E402
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS, init_agent_for_group  # noqa: E402
from bench.ce_microbench import make_inputs  # noqa: E402

CONSTS = ("CE_FAST", "CE_WARM", "CE_SWEEPS", "CE_H", "CE_DIAG", "CE_STATS", "CE_DESC", "CE_SLOTS", "CE_THETA")


def load_base(rev):
  src = subprocess.run(["git", "show", f"{rev}:nanodisco/rule_episodic.py"], capture_output=True, text=True,
                       check=True, cwd=ROOT).stdout
  d = tempfile.mkdtemp(prefix="ce_base_")
  path = os.path.join(d, "rule_episodic_base.py")
  with open(path, "w") as f:
    f.write(src)
  spec = importlib.util.spec_from_file_location("nanodisco._rule_episodic_base", path)
  mod = importlib.util.module_from_spec(spec)
  mod.__package__ = "nanodisco"
  spec.loader.exec_module(mod)
  return mod


class Cfg:
  """Set CE module constants (on every given module) and ND_CE_* env sub-flags; restore on exit."""

  def __init__(self, mods, consts, env=None):
    self.mods, self.consts, self.env = mods, consts, env or {}

  def __enter__(self):
    self.saved = [(m, {k: getattr(m, k) for k in CONSTS if hasattr(m, k)}) for m in self.mods]
    self.saved_env = {k: os.environ.get(k) for k in self.env}
    for m in self.mods:
      for k, v in self.consts.items():
        if k == "CE_STATS" and not hasattr(m, k):
          if v:
            raise RuntimeError("CE_STATS on for a module without it")
          continue
        setattr(m, k, v)
    os.environ.update(self.env)

  def __exit__(self, *a):
    for m, s in self.saved:
      for k, v in s.items():
        setattr(m, k, v)
    for k, v in self.saved_env.items():
      if v is None:
        os.environ.pop(k, None)
      else:
        os.environ[k] = v


def make_windows(g, ap, pop, scen, batch, windows, seed):
  """Per-window (agent_out, actions, rewards, terminal) with lanes = pop*scen*batch, plus params."""
  A, H = g["num_actions"], g["horizon"]
  embed, st, ac, rw, term = make_inputs(g, pop, scen, batch, windows, seed=seed)
  rng = np.random.default_rng(seed + 7)
  term = term | (rng.random(term.shape) < 0.1)  # mid-window episode ends: live mask has zeros
  phase = np.arange(H, dtype=np.float32) / max(1, H - 1)
  out = []
  keys_fn = jax.jit(lambda o: compact_agent.keys(ap, None, o, A))
  for w in range(windows):
    # (pop,scen,T,B) -> obs (T, pop*scen*B, D+1)
    s = st[:, :, w]
    obs = embed[np.arange(scen)[None, :, None, None], np.arange(batch)[None, None, None, :], s]
    obs = np.concatenate([obs, np.broadcast_to(phase[None, None, :, None, None], obs.shape[:-1] + (1,))], -1)
    flat = lambda x: np.moveaxis(x, 2, 0).reshape((x.shape[2], pop * scen * batch) + x.shape[4:])
    obs_f = flat(obs).astype(np.float32)
    ko = keys_fn(jnp.asarray(obs_f))
    ao = {"key": np.asarray(ko["key"]), "state_key": np.asarray(ko["state_key"]), "ce_obs": obs_f}
    out.append((ao, flat(ac[:, :, w]), flat(rw[:, :, w]), flat(term[:, :, w])))
  return out


def run(mod, wins, n_act, F, params, diag=False):
  """Chain the windows through mod._ce_plan under the module's current constants.
  Returns (list of qt per window, final memory, list of cids per window or None, per-window memories)."""
  lanes = wins[0][1].shape[1]
  mem = mod._ce_initial_memory(lanes, n_act, F)
  sink = mod.CE_DIAG_SINK
  del sink[:]

  def step(mem, ao, a, r, t):
    return mod._ce_plan(params, mem, ao, a, r, t)
  f = jax.jit(step)
  qs, mems = [], []
  for ao, a, r, t in wins:
    ao_d = {k: jnp.asarray(v) for k, v in ao.items()}
    q, cm = f(mem, ao_d, jnp.asarray(a), jnp.asarray(r), jnp.asarray(t))
    mem = dict(mem) | cm
    qs.append(np.asarray(q))
    mems.append(jax.device_get(mem))
  jax.effects_barrier()
  cids = [np.asarray(x[0]) for x in sink] if diag else None
  del sink[:]
  return qs, jax.device_get(mem), cids, mems


def jaxpr_text(mod, wins, n_act, F, params):
  lanes = wins[0][1].shape[1]
  mem = mod._ce_initial_memory(lanes, n_act, F)
  ao, a, r, t = wins[0]
  return str(jax.make_jaxpr(lambda m, o, a, r, t: mod._ce_plan(params, m, o, a, r, t))(
      mem, {k: jnp.asarray(v) for k, v in ao.items()}, a, r, t))


def maxabs(x, y):
  return float(np.max(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64)))) if np.size(x) else 0.0


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--base", default="a7e0efa", help="pre-change revision of nanodisco/rule_episodic.py")
  p.add_argument("--groups", default="base16,fewact")
  p.add_argument("--pop", type=int, default=2)
  p.add_argument("--scen", type=int, default=2)
  p.add_argument("--batch", type=int, default=24)
  p.add_argument("--windows", type=int, default=8)
  p.add_argument("--qtol", type=float, default=5e-3, help="max |diff| of standardised qt allowed (rounding)")
  p.add_argument("--vtol", type=float, default=1e-4, help="max |diff| of float memory leaves (ce_v) allowed")
  a = p.parse_args()
  if RE.CE_DESC != "key":
    raise SystemExit("run with ND_CE_DESC unset (key descriptor)")
  base = load_base(a.base)
  RE.KEY_EMA = base.KEY_EMA = True
  G = {g["name"]: g for g in list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)}
  fails = []
  print("jax", jax.__version__, "device", jax.devices()[0], "base", a.base, "CE_SLOTS", RE.CE_SLOTS, flush=True)

  disc = {"CE_FAST": False, "CE_WARM": True, "CE_SWEEPS": 2, "CE_H": 0}
  deploy = {"CE_FAST": False, "CE_WARM": False, "CE_SWEEPS": 20, "CE_H": 0}
  fast = {"CE_FAST": True, "CE_WARM": True, "CE_SWEEPS": 2, "CE_H": 0}
  horizon = {"CE_FAST": False, "CE_WARM": False, "CE_SWEEPS": 20, "CE_H": 6}

  for gi, gname in enumerate(a.groups.split(",")):
    g = G[gname]
    ap = init_agent_for_group(g, seed=100, hidden=64, obs_dim=17)
    A = g["num_actions"]
    kd = int(ap["key_obs"]["w"].shape[-1])
    F = A * kd
    wins = make_windows(g, ap, a.pop, a.scen, a.batch, a.windows, seed=10 + gi)
    lanes = wins[0][1].shape[1]
    gate = {"ce_gate": jnp.asarray([0.3, -0.5, 0.8, -1.2, 0.6], jnp.float32)}
    print(f"== {gname}: T={wins[0][1].shape[0]} lanes={lanes} A={A} F={F} windows={a.windows}", flush=True)

    # ---- (i) default path vs pre-change file, flag off
    for cname, consts, params in (("disc", disc, {}), ("deploy", deploy, {}), ("fast_disc", fast, {}),
                                  ("horizon6", horizon, {}), ("disc+gate", disc, gate)):
      with Cfg((RE, base), dict(consts, CE_STATS=False, CE_DIAG=False)):
        m_new = RE._ce_initial_memory(lanes, A, F)
        m_old = base._ce_initial_memory(lanes, A, F)
        init_ok = (sorted(m_new) == sorted(m_old) and
                   all(m_new[k].shape == m_old[k].shape and m_new[k].dtype == m_old[k].dtype and
                       np.array_equal(m_new[k], m_old[k]) for k in m_old))
        jx_ok = jaxpr_text(RE, wins, A, F, params) == jaxpr_text(base, wins, A, F, params)
        qn, mn, _, _ = run(RE, wins, A, F, params)
        qo, mo, _, _ = run(base, wins, A, F, params)
        bit = (sorted(mn) == sorted(mo) and all(np.array_equal(x, y) for x, y in zip(qn, qo)) and
               all(np.array_equal(mn[k], mo[k]) for k in mo))
      ok = init_ok and jx_ok and bit
      print(f"  [i ] default vs base {cname:<10} initial_memory_identical={init_ok} jaxpr_identical={jx_ok} "
            f"qt+memory_bitwise={bit} -> {'PASS' if ok else 'FAIL'}", flush=True)
      if not ok:
        fails.append(f"{gname} default-vs-base {cname}")

    # ---- (ii) flag on vs default
    cases = (("disc", disc, {}, {}), ("disc+gate", disc, gate, {}), ("deploy", deploy, {}, {}),
             ("deploy+gate", deploy, gate, {}), ("disc_scan", disc, {}, {"ND_CE_STATS_UNROLL": "0"}),
             ("fast_disc", fast, {}, {}), ("horizon6+gate", horizon, gate, {}))
    for cname, consts, params, env in cases:
      with Cfg((RE,), dict(consts, CE_STATS=False, CE_DIAG=False)):
        qd, md, _, _ = run(RE, wins, A, F, params)
      with Cfg((RE,), dict(consts, CE_STATS=False, CE_DIAG=True)):
        _, _, cd, _ = run(RE, wins, A, F, params, diag=True)
      with Cfg((RE,), dict(consts, CE_STATS=True, CE_DIAG=False), env):
        init = RE._ce_initial_memory(lanes, A, F)
        qs, ms, _, mss = run(RE, wins, A, F, params)
      with Cfg((RE,), dict(consts, CE_STATS=True, CE_DIAG=True), env):
        _, _, cs, _ = run(RE, wins, A, F, params, diag=True)
      extra_ok = set(ms) - set(md) == {"ce_tot"} and set(md) <= set(ms) and init["ce_tot"].shape == (lanes, 64, A)
      tot_exact = all(np.array_equal(m["ce_tot"], m["ce_n"].sum(-1)) for m in mss)
      cids_ok = len(cd) == len(cs) == a.windows and all(np.array_equal(x, y) for x, y in zip(cd, cs))
      qd_max = max(maxabs(x, y) for x, y in zip(qs, qd))
      leaf = {k: maxabs(ms[k], md[k]) for k in sorted(md)}
      exact_keys = ("ce_cent", "ce_used", "ce_kmean", "ce_n", "ce_rs", "ce_nr", "ce_t")
      exact_ok = all(np.array_equal(ms[k], md[k]) for k in exact_keys)
      ok = (extra_ok and tot_exact and cids_ok and exact_ok and qd_max <= a.qtol and
            all(v <= a.vtol for k, v in leaf.items()))
      print(f"  [ii] stats vs default {cname:<13} qt_maxabs={qd_max:.3g} "
            f"mem_maxabs={{{', '.join(f'{k}:{v:.3g}' for k, v in leaf.items())}}} cids_identical={cids_ok} "
            f"count/cluster_leaves_bitwise={exact_ok} ce_tot==ce_n.sum(-1)={tot_exact} only_new_leaf_ce_tot={extra_ok} "
            f"used_mean={float(np.mean(md['ce_used'])):.1f} -> {'PASS' if ok else 'FAIL'}", flush=True)
      if not ok:
        fails.append(f"{gname} stats-vs-default {cname}")

  print("RESULT", "PASS" if not fails else "FAIL " + "; ".join(fails), flush=True)
  sys.exit(1 if fails else 0)


if __name__ == "__main__":
  main()
