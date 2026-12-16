"""Held-out scoreboard: is rule B better than rule A, with a confidence interval?

  python bench/scoreboard.py A.pkl[:key] B.pkl[:key] [--ce on|off] [--reps 4] [--K 150]
                             [--groups all|g1,g2] [--json out.json]

Every claim about a discovered rule is judged here, never by a wave's own log (31 of 32
audited waves claimed a gain; 3 were real).  Design:
  * fresh held-out instances: validation_server's audit seeds (3,100,000 + ...), never used
    by discovery or fval;
  * every task group, including hidim (default: all 7 groups; the gate's 5 are --groups audit);
  * paired under common random numbers: both rules see the identical env instance, fresh
    agent init and run seed in each unit, so per-unit differences cancel that luck;
  * training horizon K150 (the deployment horizon of the synthetic suite);
  * both rules in one deployment setting: --ce on (default) evaluates both with the CE
    planner at the deployment constants (alpha 3, 20 sweeps, no warm start; R31: bolting
    CE onto a CE-free rule is +0.47 z, so this is each rule's best known deployment);
    --ce off evaluates both without it.
Metrics (modal greedy regret, lower is better): auc = mean over the whole inner-learning
validation curve (the primary metric: "curves must not degrade"), final, late.
Per unit u in cell c: d_u = (reg_A - reg_B) / mean_reps(reg_A in c), positive = B better.
Per group: mean of its cells; overall: mean over groups (equal weight).  95% CIs from a
stratified bootstrap (units resampled within each cell, 4000 draws).
Verdict on the primary metric: WIN if the overall CI is above 0 and no group's CI is below
0; LOSS if the overall CI is below 0; REGRESSION-IN-GROUP if any group's CI is below 0;
otherwise NULL.  Exit status 0 WIN, 1 otherwise, 2 error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("a", help="reference rule, pkl[:key]")
_ap.add_argument("b", help="candidate rule, pkl[:key]")
_ap.add_argument("--ce", choices=("on", "off"), default="on")
_ap.add_argument("--reps", type=int, default=4)
_ap.add_argument("--rep-offset", type=int, default=0,
                 help="first rep index (seeds 3,100,000 + 101*rep + ...); use a different offset to select "
                      "(e.g. 20) than to confirm (e.g. 40), so a choice is never confirmed on the seeds that made it. "
                      "Keep offset+reps < 1009 (seed strides stay collision-free)")
_ap.add_argument("--K", type=int, default=150)
_ap.add_argument("--groups", default="all")
_ap.add_argument("--families", default="det,stoch,noisy,sparse,det_dense,chain")
_ap.add_argument("--chunk", type=int, default=6)
_ap.add_argument("--key-ema", type=int, default=1)
_ap.add_argument("--iter-reads", type=int, default=1)
_ap.add_argument("--contrast-dir", type=int, default=None, help="default: from the artifacts (must agree)")
_ap.add_argument("--boot", type=int, default=4000)
_ap.add_argument("--json", default=None)

# Deployment CE constants: fixed here, before the rule module is imported (module constants).
_CE_DEPLOY = {"ND_CE_ALPHA": "3", "ND_CE_SWEEPS": "20", "ND_CE_WARM": "0", "ND_CE_FAST": "0",
              "ND_CE_SLOTS": "64", "ND_CE_DESC": "key", "ND_CE_H": "0", "ND_CE_AUTO": "0"}


def stratified_ci(unit, cells_of_group, boot, rng):
  """unit: [C, reps] deltas.  Returns per-group and overall (mean, lo, hi)."""
  import numpy as np
  C, R = unit.shape
  def stat(u):
    g = [np.nanmean(np.nanmean(u[idx], axis=-1)) for idx in cells_of_group.values()]
    return np.array(g + [np.nanmean(g)])
  point = stat(unit)
  draws = np.empty((boot, len(point)))
  for b in range(boot):
    pick = rng.integers(0, R, size=(C, R))
    draws[b] = stat(np.take_along_axis(unit, pick, axis=1))
  lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
  names = list(cells_of_group) + ["overall"]
  return {n: (float(point[i]), float(lo[i]), float(hi[i])) for i, n in enumerate(names)}


def verdict(ci):
  groups = {k: v for k, v in ci.items() if k != "overall"}
  ov = ci["overall"]
  if ov[2] < 0:
    return "LOSS"
  if any(v[2] < 0 for v in groups.values()):
    return "REGRESSION-IN-GROUP"
  if ov[1] > 0:
    return "WIN"
  return "NULL"


def main():
  a = _ap.parse_args()
  os.environ["ND_CE_PLAN"] = "1" if a.ce == "on" else "0"
  for k, v in _CE_DEPLOY.items():
    os.environ[k] = v
  os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
  sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  from nanodisco import compilecache
  compilecache.enable_if_unset()
  import numpy as np
  import validation_server as vs
  from nanodisco import rule_episodic
  assert rule_episodic.CE_PLAN == (a.ce == "on")
  # Architecture flags (contrast direction, dirscale) come from the artifacts; both rules share one
  # trace, so they must agree.  ND_CE_AUTO=0 above: a CE record cannot switch the planner itself.
  import pickle
  arch = [rule_episodic.apply_artifact_arch(pickle.load(open(spec.partition(":")[0], "rb"))) for spec in (a.b, a.a)]
  if arch[0] != arch[1]:
    raise SystemExit(f"rules need different architecture flags {arch}; they cannot share a grid")
  assert rule_episodic.CE_PLAN == (a.ce == "on")
  vs.set_flags(key_ema=a.key_ema, iter_reads=a.iter_reads, contrast_dir=a.contrast_dir)
  groups = list(vs._GCFG) if a.groups == "all" else (list(vs.AUDIT_GROUPS) if a.groups == "audit"
                                                       else a.groups.split(","))
  families = a.families.split(",")
  ra, _ = vs.load_rule(a.a)
  rb, _ = vs.load_rule(a.b)
  t0 = time.time()
  grid = vs.run_grid([ra, rb], groups, families, reps=tuple(range(a.rep_offset, a.rep_offset + a.reps)), K=a.K, chunk=a.chunk, log=True)
  rng = np.random.default_rng(0)
  cells_of_group = {g: [i for i, (gg, _) in enumerate(grid.cells) if gg == g] for g in groups}
  out = {"a": a.a, "b": a.b, "ce": a.ce, "K": a.K, "reps": a.reps, "rep_offset": a.rep_offset, "groups": groups, "families": families,
         "units": len(grid.cells) * a.reps, "seconds": time.time() - t0, "metrics": {}}
  for metric in ("auc", "final", "late"):
    pr = vs.paired(grid, ref=0, metric=metric)
    ci = stratified_ci(pr["unit"][1], cells_of_group, a.boot, rng)
    units = pr["unit"][1].ravel()
    units = units[np.isfinite(units)]
    out["metrics"][metric] = {"ci": ci, "verdict": verdict(ci), "wins": int((units > 0).sum()),
                              "losses": int((units < 0).sum()),
                              "mean_regret_a": float(np.nanmean(grid.metrics[metric][0])),
                              "mean_regret_b": float(np.nanmean(grid.metrics[metric][1]))}
  print(f"SCOREBOARD {a.b} vs {a.a}  ce={a.ce} K{a.K} reps={a.reps}{'@' + str(a.rep_offset) if a.rep_offset else ''} units={out['units']} "
        f"({time.time() - t0:.0f}s)   positive = B lower regret, relative to A", flush=True)
  for metric, m in out["metrics"].items():
    print(f"  {metric:5s} {m['verdict']:20s} wins/losses {m['wins']}/{m['losses']}", flush=True)
    for n, (p, lo, hi) in m["ci"].items():
      print(f"      {n:10s} {100 * p:+7.2f}%  [{100 * lo:+7.2f}, {100 * hi:+7.2f}]", flush=True)
  if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
  print("SCOREBOARD VERDICT", out["metrics"]["auc"]["verdict"], flush=True)
  return 0 if out["metrics"]["auc"]["verdict"] == "WIN" else 1


if __name__ == "__main__":
  try:
    sys.exit(main())
  except SystemExit:
    raise
  except Exception:
    import traceback
    traceback.print_exc()
    sys.exit(2)
