"""ND_CE_CARRY check (rule_episodic.CE_CARRY: in-place centroid write in the CE leader-clustering scan).

  python bench/test_ce_carry.py [--base-rev a7e0efa] [--windows 8] [--pop 2] [--scen 6] [--batch 24]

(i)  default path unchanged: rule_episodic with the flag off vs the pre-change module (git show
     BASE_REV:nanodisco/rule_episodic.py, imported side by side): identical jaxpr of _ce_plan and
     bitwise-identical qt and memory leaves over chained windows, per setting.
(ii) flag on vs flag off: max |diff| of qt and of every memory leaf, and whether the integer cluster
     ids cids (taken from the planner's ND_CE_DIAG host callback) are identical, per setting.
Settings: disc (WARM=1, SWEEPS=2), deploy (WARM=0, SWEEPS=20), each with a non-zero "ce_gate" leaf
(learned trust gate active), disc without the gate, and disc_full (8 slots: lanes fill up, so the
"lane full -> no write" branch of the scatter runs).  Inputs: per-lane random-MDP trajectories
(bench/ce_microbench.make_inputs) through the group's real agent key function (key_mode 3), for
groups base16 (A=4, T=20) and fewact (A=2, T=15); pop*scen*batch lanes flattened into one planner
batch, memory chained through --windows windows.  Exit status 1 on any failure.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
os.chdir(ROOT)

import numpy as np  # noqa: E402

SETTINGS = {
    "disc_gate": dict(WARM=True, SWEEPS=2, gate=True, SLOTS=64),
    "deploy_gate": dict(WARM=False, SWEEPS=20, gate=True, SLOTS=64),
    "disc": dict(WARM=True, SWEEPS=2, gate=False, SLOTS=64),
    "disc_full": dict(WARM=True, SWEEPS=2, gate=True, SLOTS=8),
}


def load_base(rev):
  src = subprocess.run(["git", "show", f"{rev}:nanodisco/rule_episodic.py"], cwd=ROOT, check=True,
                       capture_output=True, text=True).stdout
  path = os.path.join(tempfile.mkdtemp(prefix="ce_carry_base_"), "rule_episodic_base.py")
  with open(path, "w") as f:
    f.write(src)
  spec = importlib.util.spec_from_file_location("nanodisco._rule_episodic_base", path)
  mod = importlib.util.module_from_spec(spec)
  mod.__package__ = "nanodisco"  # its relative import (.core) resolves against the live package
  spec.loader.exec_module(mod)
  return mod


def window_inputs(g, pop, scen, batch, windows, seed):
  """Per-window planner inputs for pop*scen*batch flattened lanes."""
  import jax.numpy as jnp
  from nanodisco import agent as compact_agent
  from nanodisco.envgroups import init_agent_for_group
  from ce_microbench import make_inputs
  A, H = g["num_actions"], g["horizon"]
  ap = init_agent_for_group(g, seed=100, hidden=64, obs_dim=17)
  embed, st, ac, rw, term = make_inputs(g, pop, scen, batch, windows, seed=seed)  # embed (scen,B,S,D); rest (P,S,W,T,B)
  phase = np.arange(H, dtype=np.float32) / max(1, H - 1)
  L = pop * scen * batch
  out = []
  for w in range(windows):
    s = st[:, :, w]  # (P,S,T,B)
    obs = embed[np.arange(scen)[None, :, None, None], np.arange(batch)[None, None, None, :], s]  # (P,S,T,B,D)
    obs = np.concatenate([obs, np.broadcast_to(phase[None, None, :, None, None], obs.shape[:-1] + (1,))], -1)
    flat = lambda x: np.moveaxis(x, 2, 0).reshape((x.shape[2], L) + x.shape[4:])  # (P,S,T,B,..) -> (T,L,..)
    obs_f = jnp.asarray(flat(obs))
    ko = compact_agent.keys(ap, None, obs_f, A)
    out.append(({"key": ko["key"], "state_key": ko["state_key"], "ce_obs": obs_f},
                jnp.asarray(flat(ac[:, :, w])), jnp.asarray(flat(rw[:, :, w])), jnp.asarray(flat(term[:, :, w]))))
  return out, L, A, int(ap["key_obs"]["w"].shape[-1]) * A


class Consts:
  def __init__(self, mod, **kw):
    self.mod, self.kw = mod, kw

  def __enter__(self):
    self.saved = {k: getattr(self.mod, "CE_" + k) for k in self.kw}
    for k, v in self.kw.items():
      setattr(self.mod, "CE_" + k, v)

  def __exit__(self, *a):
    for k, v in self.saved.items():
      setattr(self.mod, "CE_" + k, v)


def run_chain(mod, inputs, L, A, F, setting, carry, diag, gate_w):
  """Chained windows through mod._ce_plan; returns (list of qt, final memory, list of cids or None)."""
  import jax
  kw = dict(PLAN=True, WARM=setting["WARM"], SWEEPS=setting["SWEEPS"], SLOTS=setting["SLOTS"], DIAG=diag)
  if hasattr(mod, "CE_CARRY"):
    kw["CARRY"] = carry
  elif carry:
    raise RuntimeError("module has no CE_CARRY")
  params = {"ce_gate": gate_w} if setting["gate"] else {}
  with Consts(mod, **kw):
    mod.CE_DIAG_SINK.clear()
    mem = mod._ce_initial_memory(L, A, F)
    fn = jax.jit(lambda m, ao, a, r, t: mod._ce_plan(params, m, ao, a, r, t))
    qts = []
    for ao, a, r, t in inputs:
      ao_in = ao if diag else {k: v for k, v in ao.items() if k != "ce_obs"}
      qt, cm = fn(mem, ao_in, a, r, t)
      mem = dict(mem) | cm
      qts.append(np.asarray(qt))
    jax.effects_barrier()
    cids = [np.asarray(x[0]) for x in mod.CE_DIAG_SINK] if diag else None
    mod.CE_DIAG_SINK.clear()
    jaxpr = str(jax.make_jaxpr(lambda m, ao, a, r, t: mod._ce_plan(params, m, ao, a, r, t))(
        mod._ce_initial_memory(L, A, F), ao_in, a, r, t)) if not diag else None
  return qts, jax.device_get(mem), cids, jaxpr


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--base-rev", default=os.environ.get("CE_CARRY_BASE_REV", "a7e0efa"))
  ap.add_argument("--groups", default="base16,fewact")
  ap.add_argument("--windows", type=int, default=8)
  ap.add_argument("--pop", type=int, default=2)
  ap.add_argument("--scen", type=int, default=6)
  ap.add_argument("--batch", type=int, default=24)
  a = ap.parse_args()
  t_start = time.time()
  import jax
  from nanodisco import rule_episodic as new
  from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
  base = load_base(a.base_rev)
  assert not hasattr(base, "CE_CARRY"), "base revision already has CE_CARRY"
  if new.CE_CARRY or new.CE_FAST or new.CE_DESC != "key" or new.CE_H != 0:
    raise SystemExit("run with ND_CE_CARRY/ND_CE_FAST unset, ND_CE_DESC=key, ND_CE_H=0")
  G = {g["name"]: g for g in list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)}
  print(f"jax {jax.__version__} device {jax.devices()[0]}  base {a.base_rev}  lanes {a.pop}x{a.scen}x{a.batch}  "
        f"windows {a.windows}", flush=True)
  ok = True
  for gi, gname in enumerate(a.groups.split(",")):
    inputs, L, A, F = window_inputs(G[gname], a.pop, a.scen, a.batch, a.windows, seed=7 + gi)
    gate_w = jax.numpy.asarray(np.random.default_rng(3).normal(scale=0.5, size=(new.CE_GATE_DIM,)), jax.numpy.float32)
    for sname, st in SETTINGS.items():
      # (i) default path vs the pre-change code
      bq, bm, _, bj = run_chain(base, inputs, L, A, F, st, False, False, gate_w)
      nq, nm, _, nj = run_chain(new, inputs, L, A, F, st, False, False, gate_w)
      same_jaxpr = bj == nj
      bit = all(np.array_equal(x, y) for x, y in zip(bq, nq)) and set(bm) == set(nm) and all(
          np.array_equal(bm[k], nm[k]) for k in bm)
      # (ii) flag on vs flag off (with the DIAG callback for cids; values do not depend on DIAG)
      oq, om, oc, _ = run_chain(new, inputs, L, A, F, st, False, True, gate_w)
      cq, cmem, cc, _ = run_chain(new, inputs, L, A, F, st, True, True, gate_w)
      diag_same = all(np.array_equal(x, y) for x, y in zip(oq, nq))
      qd = max(float(np.max(np.abs(x - y))) for x, y in zip(cq, oq))
      md = {k: float(np.max(np.abs(np.asarray(cmem[k], np.float64) - np.asarray(om[k], np.float64)))) for k in om}
      cids_same = len(oc) == len(cc) == a.windows and all(np.array_equal(x, y) for x, y in zip(oc, cc))
      used = np.asarray(om["ce_used"])
      tol_ok = qd <= 1e-4 and all(v <= 1e-4 for v in md.values()) and set(cmem) == set(om)
      res_ok = same_jaxpr and bit and diag_same and cids_same and tol_ok
      ok &= res_ok
      print(f"[{'PASS' if res_ok else 'FAIL'}] {gname:7s} {sname:12s} (i) default vs {a.base_rev}: jaxpr_identical="
            f"{same_jaxpr} bitwise={bit} | (ii) CARRY vs default: qt_maxabs={qd:.3g} "
            f"mem_maxabs={{{', '.join(f'{k}: {v:.3g}' for k, v in sorted(md.items()))}}} cids_identical={cids_same} "
            f"| used mean/max {used.mean():.1f}/{used.max()} of {st['SLOTS']}"
            f"{'' if diag_same else ' (DIAG changed values!)'}", flush=True)
  print(f"RESULT {'PASS' if ok else 'FAIL'}  ({time.time() - t_start:.0f}s)", flush=True)
  sys.exit(0 if ok else 1)


if __name__ == "__main__":
  main()
