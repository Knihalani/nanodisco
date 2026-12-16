"""Check ND_CE_LEAD_BITS (rule_episodic._ce_lead_bits) against the default CE leader clustering.

  python bench/test_ce_lead.py [--ref a7e0efa] [--pop 2] [--scen 2] [--batch 24] [--windows 8]
                               [--groups base16,fewact,hidim,biglong]

(i)  Default path bitwise unchanged: rule_episodic._ce_plan with the flag off (this tree) against
     the same function loaded from git REF (the pre-change code), on the same chained windows:
     qt, every returned memory leaf and the cluster ids must be bit for bit equal.
(ii) Flag on vs default (this tree): cluster ids identical at every (window, step, lane), qt and
     every memory leaf max |diff| reported (they are bitwise equal whenever the ids are, since the
     ids are the only thing the leader clustering hands to the rest of the planner).
     Settings: discovery (ND_CE_WARM=1, ND_CE_SWEEPS=2) and deploy (WARM=0, SWEEPS=20), each with
     a random non-zero "ce_gate" leaf in the rule params, plus stress cases: no gate, 8 slots (lanes
     fill up), theta 0.97, a finite horizon (CE_H=5, uses the per-step clock) with random
     mid-window terminals, T=40 (two bitmask words) and exact ties (duplicated descriptors with
     theta > 1, so every step opens a slot until the lane is full and then ties on argmax).
     ND_CE_FAST's leader (_ce_lead_fast) is checked the same way for reference (report only).
(iii) Near-tie census on the default runs: how close the decisive similarities come to theta and
     to each other (float64), and how far the two float32 evaluations (in-scan einsum vs the
     precomputed matmuls) are apart, i.e. how often rounding could flip a decision.

Inputs are the ones bench/ce_microbench.py uses (per-lane random-MDP trajectories through the
group's real frozen agent keys, key_mode 3), windows chained through each run's own memory.
Lanes (pop x scen x batch) are folded into the planner's batch axis (lanes are independent).
Cluster ids are captured with ND_CE_DIAG's host callback (it only adds a callback).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from nanodisco import rule_episodic as R  # noqa: E402
from nanodisco import agent as compact_agent  # noqa: E402
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS, init_agent_for_group  # noqa: E402
import ce_microbench  # noqa: E402

CONSTS = ("CE_WARM", "CE_SWEEPS", "CE_H", "CE_SLOTS", "CE_FAST", "CE_LEAD_BITS", "CE_DIAG", "CE_DESC")


def load_ref(ref):
  src = subprocess.run(["git", "show", f"{ref}:nanodisco/rule_episodic.py"], capture_output=True, text=True,
                       check=True, cwd=ROOT).stdout
  name = "nanodisco._rule_episodic_ref"
  spec = importlib.util.spec_from_loader(name, loader=None)
  mod = importlib.util.module_from_spec(spec)
  mod.__package__ = "nanodisco"
  mod.__file__ = os.path.join(ROOT, "nanodisco", "_rule_episodic_ref.py")
  exec(compile(src, mod.__file__, "exec"), mod.__dict__)
  sys.modules[name] = mod
  return mod


def group_inputs(g, pop, scen, batch, windows, seed=1, rand_term=0.0):
  """Per-window planner inputs with lanes folded into the batch axis: list of dicts."""
  embed, st, ac, rw, term = ce_microbench.make_inputs(g, pop, scen, batch, windows, seed=seed)
  A, T = g["num_actions"], g["horizon"]
  ap = init_agent_for_group(g, seed=100, hidden=64, obs_dim=17)
  L = pop * scen * batch
  phase = (np.arange(T, dtype=np.float32) / max(1, T - 1))
  si, bi = np.arange(scen)[None, :, None, None, None], np.arange(batch)[None, None, None, None, :]
  obs = embed[si, bi, st]  # (pop,scen,W,T,B,D)
  obs = np.concatenate([obs, np.broadcast_to(phase[None, None, None, :, None, None], obs.shape[:-1] + (1,))], -1)
  fold = lambda x: np.moveaxis(x, (0, 1), (3, 4)).reshape((windows, T, L) + x.shape[5:])  # (W,T,L,...)
  obs, ac, rw, term = fold(obs), fold(ac), fold(rw), fold(term)
  if rand_term > 0:
    rng = np.random.default_rng(seed + 7)
    term = term | (rng.random(term.shape) < rand_term)
  keys = jax.jit(lambda o: compact_agent.keys(ap, None, o, A))
  out = []
  for w in range(windows):
    ko = keys(jnp.asarray(obs[w]))
    out.append({"ao": {"key": ko["key"], "state_key": ko["state_key"], "ce_obs": jnp.zeros((T, L, 2), jnp.float32)},
                "a": jnp.asarray(ac[w]), "r": jnp.asarray(rw[w]), "t": jnp.asarray(term[w])})
  return out, A, ap


def dup_inputs(T=20, L=48, A=4, kd=8, windows=4, seed=3):
  """Synthetic: 5 prototype descriptors per lane, steps repeat them exactly (exact-tie case)."""
  rng = np.random.default_rng(seed)
  protos = rng.normal(size=(L, 5, A, 2 * kd)).astype(np.float32)
  out = []
  for w in range(windows):
    sid = rng.integers(0, 5, size=(T, L))
    key = jnp.asarray(protos[np.arange(L)[None], sid])
    term = np.zeros((T, L), bool); term[-1] = True
    out.append({"ao": {"key": key, "state_key": jnp.zeros((T, L, A, kd)), "ce_obs": jnp.zeros((T, L, 2), jnp.float32)},
                "a": jnp.asarray(rng.integers(0, A, (T, L)), jnp.int32),
                "r": jnp.asarray(rng.normal(size=(T, L)), jnp.float32), "t": jnp.asarray(term)})
  return out, A


def set_consts(mod, cfg):
  for k in CONSTS:
    if hasattr(mod, k) and k in cfg:
      setattr(mod, k, cfg[k])


def run(mod, cfg, params, wins, A, F, diag):
  """Chain the windows through mod._ce_plan; returns per-window (qt, mem_out, cids, mem_in)."""
  saved = {k: getattr(mod, k) for k in CONSTS if hasattr(mod, k)}
  try:
    set_consts(mod, dict(cfg, CE_DIAG=diag))
    L = wins[0]["a"].shape[1]
    mem = mod._ce_initial_memory(L, A, F)
    fn = jax.jit(lambda p, m, ao, a, r, t: mod._ce_plan(p, m, ao, a, r, t))
    res = []
    for w in wins:
      mod.CE_DIAG_SINK.clear()
      qt, cm = fn(params, mem, w["ao"], w["a"], w["r"], w["t"])
      qt, cm = jax.device_get((qt, cm))
      jax.effects_barrier()
      cids = np.asarray(mod.CE_DIAG_SINK[-1][0]) if diag else None
      res.append((np.asarray(qt), {k: np.asarray(v) for k, v in cm.items()}, cids,
                  {k: np.asarray(v) for k, v in mem.items()}))
      mem = dict(mem) | cm
    return res
  finally:
    set_consts(mod, saved)
    mod.CE_DIAG_SINK.clear()


def maxdiff(a, b):
  qd = max(float(np.nanmax(np.abs(x[0].astype(np.float64) - y[0]))) for x, y in zip(a, b))
  md = {k: max(float(np.max(np.abs(x[1][k].astype(np.float64) - y[1][k]))) for x, y in zip(a, b)) for k in a[0][1]}
  return qd, md


def bitwise(a, b, with_cids):
  ok = all(np.array_equal(x[0], y[0], equal_nan=True) and x[1].keys() == y[1].keys()
           and all(np.array_equal(x[1][k], y[1][k], equal_nan=True) for k in x[1]) for x, y in zip(a, b))
  if with_cids:
    ok = ok and all(np.array_equal(x[2], y[2]) for x, y in zip(a, b))
  return ok


# ----------------------------------------------------------------------------- near-tie census

def _dc(ao, kmean):
  key = ao["key"]
  ks = ao["state_key"].shape[-1]
  sk = key[..., ks:] if key.shape[-1] == 2 * ks else key
  desc = sk.reshape(sk.shape[0], sk.shape[1], -1).astype(jnp.float32)
  desc = desc / (jnp.linalg.norm(desc, axis=-1, keepdims=True) + 1e-3)
  dc = desc - kmean[None]
  return dc / (jnp.linalg.norm(dc, axis=-1, keepdims=True) + 1e-3)


@jax.jit
def _default_lead_sims(dc, cent0, used0, theta):
  """Copy of the default leader scan that also returns the per-step similarity rows it decides on."""
  c = cent0.shape[1]
  slot_ids = jnp.arange(c)

  def lead(carry, x):
    cent, used = carry
    sim = jnp.where(slot_ids[None] < used[:, None], jnp.einsum("bf,bcf->bc", x, cent), -jnp.inf)
    best, bs = jnp.argmax(sim, -1), jnp.max(sim, -1)
    new = (bs < theta) & (used < c)
    cid = jnp.where(new, used, best).astype(jnp.int32)
    cent = jnp.where(new[:, None, None] & (slot_ids[None, :, None] == used[:, None, None]), x[:, None, :], cent)
    return (cent, used + new.astype(jnp.int32)), (cid, sim, used, new)
  (cent, _), (cids, sims, used_t, new) = jax.lax.scan(lead, (cent0, used0), dc)
  return cent, cids, sims, used_t, new


@jax.jit
def _pre_sims(dc, cent):
  """The precomputed float32 similarities of _ce_lead_bits (same einsum specs and layout), against the
  final centroid table: slot c holds the same row in every step that can see it."""
  dcb = jnp.swapaxes(dc, 0, 1)
  return jnp.swapaxes(jnp.einsum("btf,bcf->btc", dcb, cent), 0, 1)  # (T,B,C)


def census(res, wins, theta, acc):
  """Accumulate near-tie statistics of the default decisions (res = default run with cids)."""
  for (qt, mo, cids, mi), w in zip(res, wins):
    dc = _dc(w["ao"], jnp.asarray(mi["ce_kmean"]))
    cent, cid2, sims, used_t, new = jax.device_get(_default_lead_sims(dc, jnp.asarray(mi["ce_cent"]),
                                                                      jnp.asarray(mi["ce_used"]), theta))
    acc["copy_cids_match"] &= bool(np.array_equal(cid2, cids))
    c = cent.shape[1]
    vis = np.arange(c)[None, None] < used_t[..., None]  # (T,B,C)
    pre = np.asarray(_pre_sims(dc, jnp.asarray(cent)))
    s64 = np.einsum("tbf,bcf->tbc", np.asarray(dc, np.float64), np.asarray(cent, np.float64))
    if vis.any():
      acc["max_f32_scan_vs_pre"] = max(acc["max_f32_scan_vs_pre"], float(np.max(np.abs(sims - pre)[vis])))
      acc["max_f32_scan_vs_f64"] = max(acc["max_f32_scan_vs_f64"], float(np.max(np.abs(sims - s64)[vis])))
    s64 = np.where(vis, s64, -np.inf)
    full = used_t >= c
    bs = s64.max(-1)
    margin = np.abs(bs - theta)[~full & np.isfinite(bs)]  # threshold decides only while the lane has room
    srt = np.sort(s64, -1)
    with np.errstate(invalid="ignore"):  # -inf - -inf where fewer than two slots are visible (filtered)
      gap = (srt[..., -1] - srt[..., -2])[(~new) & (vis.sum(-1) >= 2)]  # argmax decides only for non-new steps
    acc["decisions"] += int(np.prod(cids.shape))
    acc["new_steps"] += int(new.sum())
    acc["margins"].append(margin)
    acc["gaps"].append(gap)


def census_report(acc):
  m = np.concatenate(acc["margins"]) if acc["margins"] else np.zeros(0)
  g = np.concatenate(acc["gaps"]) if acc["gaps"] else np.zeros(0)
  out = {"decisions": acc["decisions"], "new_steps": acc["new_steps"], "copy_cids_match": acc["copy_cids_match"],
         "max|sim_f32_scan - sim_f32_pre|": acc["max_f32_scan_vs_pre"],
         "max|sim_f32_scan - sim_f64|": acc["max_f32_scan_vs_f64"],
         "threshold_margin": {"n": int(m.size), "min": float(m.min()) if m.size else None,
                              **{f"<{e:g}": int((m < e).sum()) for e in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)}},
         "top2_gap": {"n": int(g.size), "min": float(g.min()) if g.size else None,
                      **{f"<{e:g}": int((g < e).sum()) for e in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)}}}
  # rounding can flip a decision only if the decisive gap is below the f32 disagreement d of the two
  # evaluations; estimate P(flip) per decision from the empirical density of gaps below 1e-2
  d = max(acc["max_f32_scan_vs_pre"], 1e-7)
  if acc["decisions"]:
    out["est_flip_rate_per_decision"] = float(((m < 1e-2).sum() + (g < 1e-2).sum()) / 1e-2 * d / acc["decisions"])
  return out


# ----------------------------------------------------------------------------- main

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--ref", default="a7e0efa", help="git revision holding the pre-change rule_episodic.py")
  ap.add_argument("--pop", type=int, default=2)
  ap.add_argument("--scen", type=int, default=2)
  ap.add_argument("--batch", type=int, default=24)
  ap.add_argument("--windows", type=int, default=8)
  ap.add_argument("--groups", default="base16,fewact,hidim,biglong")
  a = ap.parse_args()
  t_start = time.time()
  if R.CE_DESC != "key":
    raise SystemExit("run with ND_CE_DESC=key (the descriptor _ce_lead_bits applies to)")
  ref = load_ref(a.ref)
  G = {g["name"]: g for g in list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)}
  gate = jnp.asarray(np.random.default_rng(5).normal(size=(R.CE_GATE_DIM,)) * 0.5, jnp.float32)
  base = {"CE_FAST": False, "CE_LEAD_BITS": False, "CE_H": 0, "CE_SLOTS": 64, "CE_DESC": "key"}
  DISC = dict(base, CE_WARM=True, CE_SWEEPS=2)
  DEPLOY = dict(base, CE_WARM=False, CE_SWEEPS=20)
  failures = []
  new_acc = lambda: {"decisions": 0, "new_steps": 0, "margins": [], "gaps": [], "copy_cids_match": True,
                     "max_f32_scan_vs_pre": 0.0, "max_f32_scan_vs_f64": 0.0}
  cens = {"theta=0.9, disc inputs, all groups": new_acc(), "theta=0.97, base16": new_acc()}

  def case(label, cfg, params, wins, A, F, do_census=None, theta=R.CE_THETA, check_ref=True):
    row = {"case": label}
    if check_ref:  # (i) default path: this tree vs the pre-change code, flag off
      for diag in (False, True):
        cur, old = run(R, cfg, params, wins, A, F, diag), run(ref, cfg, params, wins, A, F, diag)
        ok = bitwise(cur, old, diag)
        row[f"default_bitwise_vs_ref{'(cids)' if diag else ''}"] = ok
        if not ok:
          failures.append(f"{label}: default path differs from {a.ref} (diag={diag})")
    dflt = run(R, cfg, params, wins, A, F, True)
    for name, flags in (("bits", {"CE_LEAD_BITS": True}), ("fast_lead", {"CE_FAST": True})):
      got = run(R, dict(cfg, **flags), params, wins, A, F, True)
      same = all(np.array_equal(x[2], y[2]) for x, y in zip(got, dflt))
      if name == "fast_lead":  # CE_FAST also folds the normalisation into the VI: ids only
        row["fast_lead_cids_identical"] = same
        continue
      qd, md = maxdiff(got, dflt)
      row.update({"bits_cids_identical": same, "bits_qt_maxabs": qd, "bits_mem_maxabs": md,
                  "bits_bitwise": bitwise(got, dflt, True)})
      if not same:
        n_bad = sum(int((x[2] != y[2]).sum()) for x, y in zip(got, dflt))
        row["bits_cids_mismatches"] = n_bad
        failures.append(f"{label}: LEAD_BITS cluster ids differ at {n_bad} (step, lane) entries")
      elif qd > 1e-4 or max(md.values()) > 1e-4:
        failures.append(f"{label}: LEAD_BITS outputs differ beyond rounding ({qd}, {md})")
    row["used_mean_max_after"] = [float(dflt[-1][1]["ce_used"].mean()), int(dflt[-1][1]["ce_used"].max())]
    if do_census:
      census(dflt, wins, theta, cens[do_census])
      if not cens[do_census]["copy_cids_match"]:
        failures.append(f"{label}: census copy of the default scan disagrees with _ce_plan")
    print("CASE", row, flush=True)

  for gname in a.groups.split(","):
    g = G[gname]
    wins, A, agp = group_inputs(g, a.pop, a.scen, a.batch, a.windows)
    F = A * int(agp["key_obs"]["w"].shape[-1])
    print(f"group {gname}: T={g['horizon']} A={A} F={F} lanes={a.pop * a.scen * a.batch} windows={a.windows}", flush=True)
    case(f"{gname}/disc+gate", DISC, {"ce_gate": gate}, wins, A, F, do_census="theta=0.9, disc inputs, all groups")
    case(f"{gname}/deploy+gate", DEPLOY, {"ce_gate": gate}, wins, A, F)
    if gname == "base16":
      case(f"{gname}/disc(no gate)", DISC, {}, wins, A, F)
      case(f"{gname}/disc+gate slots=8", dict(DISC, CE_SLOTS=8), {"ce_gate": gate}, wins, A, F)
      case(f"{gname}/deploy+gate theta=0.97", DEPLOY, {"ce_gate": gate, "ce_theta": jnp.float32(0.97)}, wins, A, F,
           do_census="theta=0.97, base16", theta=0.97)
      wt, _, _ = group_inputs(g, a.pop, a.scen, a.batch, a.windows, seed=4, rand_term=0.1)
      case(f"{gname}/H=5 rand-term+gate", dict(base, CE_WARM=False, CE_SWEEPS=20, CE_H=5), {"ce_gate": gate},
           wt, A, F)
  dw, dA = dup_inputs()
  case("synthetic exact ties theta=1.5 slots=8", dict(DISC, CE_SLOTS=8), {"ce_gate": gate, "ce_theta": jnp.float32(1.5)},
       dw, dA, dA * 8)
  for k, acc in cens.items():
    print(f"CENSUS [{k}]", census_report(acc), flush=True)
  print(f"elapsed {time.time() - t_start:.1f}s", flush=True)
  if failures:
    print("FAIL", *failures, sep="\n  ")
    sys.exit(1)
  print("ALL PASS")


if __name__ == "__main__":
  main()
