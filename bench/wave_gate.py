"""Wave gate: accept a discovery wave's output only if it beats its input on fresh, CRN-paired held-out data.

Motivation: a fresh-seed audit found 4 of 6 waves did not improve held-out regret (3 regressed by 8-19%)
while every log claimed +2-6% -- exactly what max-of-noisy-evaluations selection produces.

Usage
  python bench/wave_gate.py checkpoints/round11_wave.pkl --contrast-dir 1 --log logs/round11.log
  python bench/wave_gate.py --a old.pkl --b new.pkl          # two rule pickles (a = incumbent)
Checkpoint mode compares initial_rule (incumbent) vs best_rule (or --cand-key rule).

Evaluation (bench/validation_server.py): 5 groups x 6 families = 30 cells, K150, B24, 1024 slots, fresh
seeds 3,100,000+10007*gi+1009*fi+101*rep, fresh init_agent_for_group agent per unit, KEY_EMA=True,
ITER_READS=1 (+ wave flags), both rules on identical env/agent/run seeds; one compile per group.

Statistics (unit = cell; positive delta = candidate better):
  delta_c = mean_rep(reg_inc - reg_cand) / mean_rep(reg_inc)
  look k: z_k = mean(delta) / (sd(delta)/sqrt(C)); O'Brien-Fleming two-sided bounds b_k = c_L*sqrt(L/k)
     z_k >= b_k  -> ACCEPT (stop)           z_k <= -b_k -> REJECT, regression (stop)
     z_k <  0 at k >= 2 -> REJECT, futility (stop; non-binding, conservative for adoption)
     final look without crossing -> REJECT, not shown to improve
  --stat strat uses z_strat = mean(delta) / sqrt(pooled within-cell seed var / (C*reps)) instead: the estimand is
  the fixed 30-cell suite (seeds random), ~4x more power for small effects, >=2 reps per look.
  Also reported: cell-bootstrap 95% CI, cell sign test, Wilcoxon, pair-level sign SPRT (--rule sprt uses it
  as the stopping rule instead: H0 p=.5 vs H1 p=.5+d on unit-level wins), late-window and worst-seed deltas.
  --min-effect requires the point estimate to exceed it as well.
Exit status: 0 ACCEPT, 1 REJECT, 2 error.  --json writes the full record.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats

import validation_server as vs

# two-sided alpha=0.05 O'Brien-Fleming constants c_L (Jennison & Turnbull table 2.3)
OBF_C = {1: 1.960, 2: 1.977, 3: 2.004, 4: 2.024, 5: 2.040, 6: 2.053, 8: 2.072, 10: 2.087}


def obf_bound(k, L):
  c = OBF_C.get(L) or OBF_C[min(OBF_C, key=lambda x: abs(x - L))]
  return c * math.sqrt(L / k)


# ---------------------------------------------------------------- log-claim null
_GEN = re.compile(r"^(\d+) center (\S+) eliteval (\S+) .*best (\S+) elapsed (\S+)")


def log_claim_null(path):
  """Claimed gain (best-initial)/|initial| vs E[max of N iid N(0,s^2)] / |initial|.

  s = sd of logged center/elite validation fitnesses; N = 2 evaluations per generation (center, elite),
  generation count extrapolated from the elapsed-time of logged generations to the wave's total seconds."""
  init, vals, best, gens, el, total = None, [], None, [], [], None
  for line in open(path):
    line = line.strip()
    if line.startswith("initial "):
      init = float(line.split()[1])
    m = _GEN.match(line)
    if m:
      g, c, e, b, t = int(m[1]), float(m[2]), float(m[3]), float(m[4]), float(m[5])
      vals += [c, e]; best = b; gens.append(g); el.append(t)
    if "DONE" in line and "seconds" in line:
      toks = line.split()
      best = float(toks[toks.index("seconds") - 1]); total = float(toks[toks.index("seconds") + 1])
  if init is None or len(vals) < 4:
    return None
  if len(gens) >= 2:
    per_gen = (el[-1] - el[0]) / max(gens[-1] - gens[0], 1)
    n_gen = gens[-1] + 1 + max(0, int(((total or el[-1]) - el[-1]) / per_gen))
  else:
    n_gen = gens[-1] + 1
  N = 2 * n_gen
  s = float(np.std(vals, ddof=1))
  # E[max of N iid N(0,1)] by quadrature
  x = np.linspace(-8, 8, 20001)
  emax = float(np.trapezoid(x * N * stats.norm.pdf(x) * stats.norm.cdf(x) ** (N - 1), x))
  claim = (best - init) / abs(init)
  null = emax * s / abs(init)
  p = 1.0 - stats.norm.cdf((best - init) / s) ** N
  return {"initial": init, "best": best, "claimed_gain": claim, "N_evals": N, "s": s,
          "null_expected_max_gain": null, "p_claim_under_null": float(p),
          "claim_explained_by_noise": bool(claim <= 2 * null or p > 0.05)}


# ---------------------------------------------------------------- statistics
def analyse(grid, metric="final", n_boot=10000, seed=0):
  p = vs.paired(grid, 0, metric)
  cell = p["cell"][1]; cell = cell[np.isfinite(cell)]
  unit = p["unit"][1].ravel(); unit = unit[np.isfinite(unit)]
  C = len(cell)
  mean = float(np.mean(cell)); sd = float(np.std(cell, ddof=1))
  z = mean / (sd / math.sqrt(C)) if sd > 0 else 0.0
  rng = np.random.default_rng(seed)
  boots = np.mean(cell[rng.integers(0, C, (n_boot, C))], axis=1)
  wins = int(np.sum(cell > 0)); losses = int(np.sum(cell < 0))
  sign_p = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else 1.0
  try:
    wil_p = float(stats.wilcoxon(cell).pvalue)
  except ValueError:
    wil_p = 1.0
  uw = int(np.sum(unit > 0)); ul = int(np.sum(unit < 0))
  # stratified (fixed-suite) z: SE from pooled within-cell seed variance only; needs >= 2 reps per cell
  U = p["unit"][1]
  r = U.shape[-1]
  z_strat = None
  if r >= 2:
    sw2 = float(np.nanmean(np.nanvar(U, axis=-1, ddof=1)))
    z_strat = mean / math.sqrt(sw2 / (C * r)) if sw2 > 0 else 0.0
  return {"metric": metric, "cells": C, "units": int(unit.size), "mean_delta": mean, "z": z, "z_strat": z_strat,
          "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
          "cell_wins": wins, "cell_losses": losses, "sign_p": sign_p, "wilcoxon_p": wil_p,
          "unit_wins": uw, "unit_losses": ul, "unit_sd": float(np.std(unit, ddof=1)) if unit.size > 1 else None,
          "worst_seed_delta": float(np.nanmean(p["worst_seed"][1]))}


def sprt_llr(wins, losses, d=0.15):
  p1 = 0.5 + d
  return wins * math.log(p1 / 0.5) + losses * math.log((1 - p1) / 0.5)


# ---------------------------------------------------------------- catch (optional, informational/veto)
def catch_paired(rules, n_seeds=4, inner_steps=300, slots=1024):
  """Paired Catch final greedy return (mean of last 4 validation rows); fresh agent per seed.  Higher=better."""
  import jax, jax.numpy as jnp
  from nanodisco import catch, agent as compact_agent, meta_train, rule_episodic
  from nanodisco.core import Adam
  from nanodisco.discovery.evaluate import _split_static, _join_static
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  from catch_nano_eval import greedy_validation, ROWS, COLS, A
  batch = 64
  env = catch.init(batch, ROWS, COLS)
  vf = greedy_validation({"rows": ROWS, "cols": COLS, "batch_size": batch, "num_actions": A}, hidden=64)
  mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64, value_dim=64, slots=slots)
  split = [_split_static(r) for r in rules]
  rst = split[0][1]
  rstack = jax.tree.map(lambda *a: jnp.stack(a), *[r for r, _ in split])
  seeds = [3_200_000 + 101 * i for i in range(n_seeds)]
  agents = jax.tree.map(lambda *a: jnp.stack(a), *[
      compact_agent.init_params(jax.random.PRNGKey(s), ROWS * COLS, A, hidden=64, latent=8, rank=8, torso=(48,),
                                key_dim=32, key_mode=3, key_center=0) for s in seeds])

  @jax.jit
  def prog(rstack, agents, seeds):
    def one(rp, ag, s):
      rp = _join_static(rp, rst)
      def env_step(rng, state, action):
        return catch.step(rng, state, action, env)
      es, obs, _, _ = catch.reset(jax.random.PRNGKey(51000 + s), env)
      h = compact_agent.initial_state(batch, 64)
      rngs = jax.random.split(jax.random.PRNGKey(52000 + s), (inner_steps, ROWS))
      _, vals = meta_train.scan_online_inner_updates_adam_curve_vec(
          ag, Adam.init(ag), rp, mem, env_step, es, obs, h, rngs, A, 64, 1e-2, vf, val_dim=1,
          y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_episodic, validation_stride=15)
      return vals[:, 0]
    return jax.vmap(lambda rp: jax.vmap(lambda ag, s: one(rp, ag, s))(agents, seeds))(rstack)
  t0 = time.time()
  v = np.asarray(prog(rstack, agents, jnp.asarray(seeds, dtype=jnp.int32)))   # [R, S, T]
  fin = np.array([[np.mean(row[np.isfinite(row)][-4:]) for row in r] for r in v])
  d = fin[1] - fin[0]
  return {"seeds": n_seeds, "inc_final": fin[0].tolist(), "cand_final": fin[1].tolist(),
          "mean_delta_return": float(np.mean(d)), "wins": int(np.sum(d > 0)), "losses": int(np.sum(d < 0)),
          "seconds": time.time() - t0}


# ---------------------------------------------------------------- gate
def gate(inc, cand, *, looks=4, reps_per_look=1, rule="obf", stat="cells", min_effect=0.0, sprt_d=0.15, alpha=0.05,
         groups=vs.AUDIT_GROUPS, families=vs.AUDIT_FAMILIES, K=150, chunk=6, log=print, stop=True):
  """Group-sequential paired gate.  stop=False runs every look (calibration) but keeps the first decision."""
  grid = None; history = []; decision = None; reason = None; stop_look = None
  A_s, B_s = math.log((1 - 0.2) / alpha), math.log(0.2 / (1 - alpha))   # SPRT bounds, beta=0.2
  t0 = time.time()
  for k in range(1, looks + 1):
    reps = range((k - 1) * reps_per_look, k * reps_per_look)
    g = vs.run_grid([inc, cand], groups, families, reps=reps, K=K, chunk=chunk)
    grid = g if grid is None else grid.merge(g)
    st = analyse(grid)
    st["look"] = k; st["elapsed_s"] = time.time() - t0
    st["late_mean_delta"] = analyse(grid, "late")["mean_delta"]
    b = obf_bound(k, looks)
    st["obf_bound"] = b
    zz = st["z_strat"] if stat == "strat" else st["z"]
    st["z_used"] = zz
    llr = sprt_llr(st["unit_wins"], st["unit_losses"], sprt_d); st["sprt_llr"] = llr
    history.append(st)
    log(f"look {k}/{looks}: {st['units']} paired units  delta {st['mean_delta']:+.4f} "
        f"CI[{st['ci95'][0]:+.4f},{st['ci95'][1]:+.4f}]  z {st['z']:+.2f}"
        + (f" z_strat {st['z_strat']:+.2f}" if st['z_strat'] is not None else "") + f" (bound {b:.2f}, {stat})  "
        f"cells {st['cell_wins']}W/{st['cell_losses']}L sign p {st['sign_p']:.3g}  wilcoxon p {st['wilcoxon_p']:.3g}  "
        f"late {st['late_mean_delta']:+.4f}  worst-seed {st['worst_seed_delta']:+.4f}  "
        f"sprt {llr:+.2f} [{B_s:.2f},{A_s:.2f}]  t={st['elapsed_s']:.0f}s")
    if decision is not None:
      pass
    elif rule == "obf":
      if zz >= b and st["mean_delta"] > min_effect:
        decision, reason = "ACCEPT", f"OBF efficacy bound crossed at look {k} ({stat})"
      elif zz <= -b:
        decision, reason = "REJECT", f"OBF harm bound crossed at look {k} ({stat}, regression)"
      elif k >= 2 and zz < 0 and k < looks:
        decision, reason = "REJECT", f"futility at look {k} (z<0)"
    else:
      if llr >= A_s and st["mean_delta"] > min_effect:
        decision, reason = "ACCEPT", f"sign SPRT upper bound at look {k}"
      elif llr <= B_s:
        decision, reason = "REJECT", f"sign SPRT lower bound at look {k}"
    if decision and stop_look is None:
      stop_look = k
      if stop:
        break
  if decision is None:
    decision, reason = "REJECT", f"no bound crossed after {looks} looks (not shown to improve)"
    stop_look = looks
  h = history[stop_look - 1]
  return {"decision": decision, "reason": reason, "looks": history, "stop_look": stop_look,
          "seconds": h["elapsed_s"], "units_used": h["units"], "runs_used": 2 * h["units"],
          "total_seconds": time.time() - t0, "cells": [list(c) for c in grid.cells],
          "raw_final": grid.metrics["final"].tolist()}   # [2 rules, cells, reps] modal regret


def main():
  from nanodisco import compilecache
  compilecache.enable_if_unset()  # bitwise-neutral; ND_COMPILE_CACHE=0 opts out
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("ckpt", nargs="?", help="wave checkpoint (initial_rule vs best_rule)")
  ap.add_argument("--cand-key", default="best_rule", help="best_rule | rule")
  ap.add_argument("--a", help="incumbent rule pkl[:key]"); ap.add_argument("--b", help="candidate rule pkl[:key]")
  ap.add_argument("--log", help="wave log for the log-claim null check")
  ap.add_argument("--looks", type=int, default=4); ap.add_argument("--reps-per-look", type=int, default=1)
  ap.add_argument("--rule", choices=("obf", "sprt"), default="obf")
  ap.add_argument("--stat", choices=("cells", "strat"), default="cells",
                  help="cells: cells are random units (audit recipe; generalises to new cells, detects >~10%%); "
                       "strat: fixed 30-cell suite, within-cell seed variance only (detects ~5%%; forces >=2 reps/look)")
  ap.add_argument("--min-effect", type=float, default=0.0)
  ap.add_argument("--no-stop", action="store_true", help="run all looks (for calibration)")
  ap.add_argument("--contrast-dir", type=int, default=None); ap.add_argument("--dirscale", type=float, default=None)
  ap.add_argument("--iter-reads", type=int, default=1)
  ap.add_argument("--groups", default=",".join(vs.AUDIT_GROUPS))
  ap.add_argument("--K", type=int, default=150)
  ap.add_argument("--chunk", type=int, default=6, help="fixed vmap width (keep constant). Keep 6 on GPU too: a look has len(families) x reps units per group, so a wider chunk only pads (48 = 8x padded rows, ~6.7x slower on a T4)")
  ap.add_argument("--catch", type=int, default=0, help="also run N paired Catch seeds (informational)")
  ap.add_argument("--catch-veto", action="store_true", help="REJECT if Catch return drops on a majority of seeds")
  ap.add_argument("--json", default=None)
  a = ap.parse_args()
  if a.ckpt:
    import pickle
    d = pickle.load(open(a.ckpt, "rb"))
    from nanodisco import rule_episodic
    rule_episodic.apply_artifact_arch(d)
    inc, cand = d["initial_rule"], (d.get(a.cand_key) or d["rule"])
  else:
    inc, cand = vs.load_rule(a.a)[0], vs.load_rule(a.b)[0]
  vs.set_flags(True, a.iter_reads, contrast_dir=a.contrast_dir, dirscale=a.dirscale)
  out = {"ckpt": a.ckpt, "a": a.a, "b": a.b, "flags": {"KEY_EMA": True, "ITER_READS": a.iter_reads,
                                                        "CONTRAST_DIR": vs.rule_episodic.CONTRAST_DIR}}
  if a.log:
    out["log_null"] = ln = log_claim_null(a.log)
    if ln:
      print(f"log claim: {ln['claimed_gain']:+.2%} over initial; max-of-{ln['N_evals']} noise null "
            f"E={ln['null_expected_max_gain']:+.2%} (s={ln['s']:.4f}), P(claim|null)={ln['p_claim_under_null']:.2f}"
            f" -> {'explained by noise' if ln['claim_explained_by_noise'] else 'exceeds noise'}", flush=True)
  if a.stat == "strat":
    a.reps_per_look = max(2, a.reps_per_look)
  res = gate(inc, cand, looks=a.looks, reps_per_look=a.reps_per_look, rule=a.rule, stat=a.stat, min_effect=a.min_effect,
             groups=a.groups.split(","), K=a.K, chunk=a.chunk, log=lambda s: print(s, flush=True), stop=not a.no_stop)
  out.update(res)
  if a.catch:
    c = catch_paired([inc, cand], a.catch)
    out["catch"] = c
    print(f"catch: mean delta return {c['mean_delta_return']:+.3f} ({c['wins']}W/{c['losses']}L of {c['seeds']}) "
          f"{c['seconds']:.0f}s", flush=True)
    if a.catch_veto and out["decision"] == "ACCEPT" and c["losses"] > c["seeds"] // 2:
      out["decision"], out["reason"] = "REJECT", "catch veto: return dropped on a majority of seeds"
  print(f"WAVE GATE: {out['decision']} -- {out['reason']}  ({out['runs_used']} runs, {out['seconds']:.0f}s)", flush=True)
  if a.json:
    json.dump(out, open(a.json, "w"), indent=1, default=float)
  sys.exit(0 if out["decision"] == "ACCEPT" else 1)


if __name__ == "__main__":
  main()
