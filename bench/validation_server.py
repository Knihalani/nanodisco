"""Paired, compile-once, vmapped held-out validation for N rules x S seeds x cells (D5-P2).

Every rule sees exactly the same (env instance, fresh-agent seed, run seed) per unit
(common random numbers), so per-unit differences against a reference rule cancel
env/agent/RNG luck.  One XLA program per (group shape, K, n_rules, n_runs-per-chunk):
all six families of a group, all seeds and all rules are vmapped into it (family
differences are array-valued; reward_noise is made a traced scalar so the six
families share one static signature -- numerically identical for noise 0 since
0*N(0,1)=0 and the noise RNG is split unconditionally).

Fresh seeds follow the audit recipe and are never used by discovery or fval:
  env_seed = 3_100_000 + 10007*gi + 1009*fi + 101*rep
  agent    = envgroups.init_agent_for_group(group, seed=env_seed)
  run seed = env_seed (PRNGKey(42000+seed) rollouts, PRNGKey(43000+seed) reset)

Metrics per run (modal greedy regret, lower is better; vals[..., 2]):
  final = vals[-1]   (== the audit's vals[-1][2])
  late  = mean of validation rows in the last 25% of inner steps
  auc   = mean of all validation rows
Per cell: tail = worst (max) seed regret.

Library:  run_grid(rules, ...) -> Grid;  paired(grid, ref=0) -> per-cell diffs.
CLI:      python bench/validation_server.py rule_a.pkl[:key] rule_b.pkl[:key] ... \
            [--reps 2] [--groups base16,...] [--K 150] [--bench-seq] [--json out]
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import pickle
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
  sys.path.insert(0, _ROOT)

import numpy as np
import jax
import jax.numpy as jnp

from nanodisco import rule_episodic, mdps
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS, make_one_env, init_agent_for_group
from nanodisco.discovery.evaluate import _eval_discovered_program, _split_static, eval_discovered

AUDIT_GROUPS = ("base16", "chainlike", "fewact", "manyact", "hidim")
AUDIT_FAMILIES = ("det", "stoch", "noisy", "sparse", "det_dense", "chain")
_GCFG = {g["name"]: g for g in tuple(GROUP_CONFIGS) + tuple(HIGHDIM_GROUPS)}
SEED_BASE = 3_100_000


def env_seed(gi, fi, rep):
  return SEED_BASE + 10007 * gi + 1009 * fi + 101 * rep


def set_flags(key_ema=True, iter_reads=1, contrast_dir=None, dirscale=None):
  """Module-level rule flags; must be set before the first trace."""
  rule_episodic.KEY_EMA = bool(key_ema)
  rule_episodic.ITER_READS = int(iter_reads)
  if contrast_dir is not None:
    rule_episodic.CONTRAST_DIR = bool(contrast_dir)
    os.environ["ND_CONTRAST_DIR"] = "1" if contrast_dir else "0"
  if dirscale is not None:
    os.environ["ND_DIRSCALE"] = str(dirscale)


def load_rule(spec):
  """'path.pkl' (best_rule|rule) or 'path.pkl:key' (e.g. :initial_rule)."""
  path, _, key = spec.partition(":")
  d = pickle.load(open(path, "rb"))
  if key:
    return d[key], d
  return (d.get("best_rule") or d["rule"]), d


# ---------------------------------------------------------------- units / envs
_ENV_CACHE = {}


def make_unit(group, gi, family, fi, rep, batch=24):
  """(env with traced reward_noise, qtab, vtab, agent, run_seed) for one unit.  Cached."""
  k = (group, gi, family, fi, rep, batch)
  if k in _ENV_CACHE:
    return _ENV_CACHE[k]
  g = _GCFG[group]
  s = env_seed(gi, fi, rep)
  e = make_one_env(family, s, batch, g["num_states"], g["num_actions"], g["horizon"],
                   obs_dim=g.get("obs_dim", 16), embed_mode=g.get("embed_mode", "unit"))
  q, v = mdps.q_tables(e, gamma=0.99)
  e["reward_noise"] = np.float32(e.get("reward_noise", 0.0))   # traced -> one compile for all families
  ag = init_agent_for_group(g, seed=s)
  _ENV_CACHE[k] = (e, np.asarray(q), np.asarray(v), ag, s)
  return _ENV_CACHE[k]


# ---------------------------------------------------------------- the program
@functools.partial(jax.jit, static_argnames=("rule_static", "env_static", "inner_steps", "validation_stride"))
def _grid_program(rules, memory, agents, env_arrays, qtabs, vtabs, seeds, inner_lr, *, rule_static,
                  env_static, inner_steps, validation_stride):
  """rules: stacked [R,...]; agents/env/q/v/seeds stacked [N,...].  Returns vals [R,N,T,3]."""
  def run(rp, ag, ea, q, v, s):
    _, vals = _eval_discovered_program.__wrapped__(
        rp, memory, ag, ea, q, v, inner_lr, s, rule_static=rule_static, env_static=env_static,
        rule_impl=rule_episodic, inner_steps=inner_steps, y_cost=0.0, z_cost=0.0,
        validation_stride=validation_stride)
    return vals                                       # drop finals: memory-heavy, unused
  over_runs = jax.vmap(run, in_axes=(None, 0, 0, 0, 0, 0))
  return jax.vmap(over_runs, in_axes=(0, None, None, None, None, None))(
      rules, agents, env_arrays, qtabs, vtabs, seeds)


def _stack(xs):
  return jax.tree.map(lambda *a: jnp.stack([jnp.asarray(x) for x in a]), *xs)


def summarize_curve(vals, K):
  """vals [..., T, 3] -> dict of [...] arrays (modal regret)."""
  m = vals[..., 2]
  rows = np.arange(m.shape[-1])
  late = rows >= int(0.75 * K)
  return {"final": m[..., -1], "late": np.nanmean(np.where(late, m, np.nan), axis=-1),
          "auc": np.nanmean(m, axis=-1)}


class Grid:
  """Results: metric arrays shaped [R, n_cells, reps]; cells listed in .cells."""

  def __init__(self, cells, reps, metrics, seconds, compiles):
    self.cells, self.reps, self.metrics, self.seconds, self.compiles = cells, reps, metrics, seconds, compiles

  def merge(self, other):
    assert self.cells == other.cells
    m = {k: np.concatenate([self.metrics[k], other.metrics[k]], axis=2) for k in self.metrics}
    return Grid(self.cells, self.reps + other.reps, m, self.seconds + other.seconds,
                self.compiles + other.compiles)


def run_grid(rules, groups=AUDIT_GROUPS, families=AUDIT_FAMILIES, reps=(0,), K=150, batch=24,
             slots=1024, value_dim=64, inner_lr=1e-2, chunk=6, log=False):
  """Evaluate every rule on every (group, family, rep) unit with CRN pairing.

  rules: list of rule pytrees with identical structure/static fields (stacked on a rule axis).
  chunk: runs per launch, fixed (padded) so results are reproducible across batching; keep it constant
  within an experiment.  Default 6 = one rep of the six families (CPU-optimal; raise on GPU, e.g. 48).
  """
  # "_ce_*" entries are the CE planner's provenance record (read by apply_artifact_arch, never by
  # apply_rule): drop them so a CE-discovered rule and a CE-free one can share a grid.  Whether CE
  # runs is the module state (rule_episodic.CE_PLAN), the same for every rule in the grid.
  rp_list = [_split_static({k: v for k, v in r.items() if not str(k).startswith("_ce_")}) for r in rules]
  if any("ce_gate" in r for r, _ in rp_list):
    # a rule without the learned CE gate == the same rule with a zero gate (bitwise, test_ce_gate)
    gdim = next(np.shape(r["ce_gate"]) for r, _ in rp_list if "ce_gate" in r)
    rp_list = [(r if "ce_gate" in r else r | {"ce_gate": np.zeros(gdim, np.float32)}, st) for r, st in rp_list]
  rule_static = rp_list[0][1]
  if any(st != rule_static for _, st in rp_list):
    raise ValueError("rules differ in static fields; evaluate them in separate grids")
  rstack = _stack([r for r, _ in rp_list])
  mem = rule_episodic.initial_memory(12, batch, value_dim=value_dim, slots=slots)
  reps = tuple(reps)
  cells = [(g, f) for g in groups for f in families]
  R = len(rules)
  out = {k: np.full((R, len(cells), len(reps)), np.nan) for k in ("final", "late", "auc")}
  t0 = time.time()
  # Every launch is built up front (host-side, cached, seeded => order-free), then the
  # independent (group, chunk) launches are dispatched.  On CPU a single thread runs one
  # program at a time, so ND_GATE_WORKERS threads (default 4 on CPU, 1 on GPU) overlap
  # one group's compile/execution with another's.  Same executables, same fixed chunk
  # width, results scattered back by unit index: bitwise identical to serial dispatch.
  launches = []
  for g in groups:
    gi = AUDIT_GROUPS.index(g) if g in AUDIT_GROUPS else 50 + list(_GCFG).index(g)
    units = [(ci, fi, ri) for ci, (gg, f) in enumerate(cells) if gg == g
             for fi in [AUDIT_FAMILIES.index(f) if f in AUDIT_FAMILIES else 50 + families.index(f)]
             for ri in range(len(reps))]
    for start in range(0, len(units), chunk):
      part = units[start:start + chunk]
      # Always pad to exactly `chunk` runs: one executable per group AND a fixed vmap width.  Per-run
      # results depend (chaotically, via float summation order) on the launch width, so a fixed width
      # makes every unit's value invariant to how reps are grouped into looks/batches.
      pad = part + [part[-1]] * (chunk - len(part))
      built = [make_unit(g, gi, cells[ci][1], fi, reps[ri], batch) for ci, fi, ri in pad]
      launches.append((g, start, len(units), part, built))

  def launch(job):
    g, start, n_units, part, built = job
    split = [_split_static(b[0]) for b in built]
    env_static = split[0][1]
    # CE planner leaves for this group's agent and action count (identity when ND_CE_PLAN is off)
    mem_g = rule_episodic.ce_extend_memory(mem, batch, built[0][3], _GCFG[g]["num_actions"])
    vals = _grid_program(rstack, mem_g, _stack([b[3] for b in built]), _stack([e for e, _ in split]),
                         _stack([b[1] for b in built]), _stack([b[2] for b in built]),
                         jnp.asarray([b[4] for b in built], dtype=jnp.int32), jnp.float32(inner_lr),
                         rule_static=rule_static, env_static=env_static, inner_steps=int(K),
                         validation_stride=10)
    vals = np.asarray(vals)[:, :len(part)]
    if log:
      print(f"  [{g}] {start + len(part)}/{n_units} units x {R} rules  t={time.time() - t0:.0f}s", flush=True)
    return part, vals

  before = _grid_program._cache_size()
  workers = int(os.environ.get("ND_GATE_WORKERS", "4" if jax.default_backend() == "cpu" else "1"))
  if workers > 1 and len(launches) > 1:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(workers, len(launches))) as ex:
      results = list(ex.map(launch, launches))
  else:
    results = [launch(j) for j in launches]
  compiles = _grid_program._cache_size() - before
  for part, vals in results:
    s = summarize_curve(vals, K)
    for j, (ci, fi, ri) in enumerate(part):
      for k in out:
        out[k][:, ci, ri] = s[k][:, j]
  return Grid(cells, list(reps), out, time.time() - t0, compiles)


def run_sequential(rules, groups, families, reps, K=150, batch=24, slots=1024, value_dim=64):
  """fval_v4-style reference path: one eval_discovered call per (rule, unit)."""
  mem = rule_episodic.initial_memory(12, batch, value_dim=value_dim, slots=slots)
  cells = [(g, f) for g in groups for f in families]
  out = np.full((len(rules), len(cells), len(reps)), np.nan)
  t0 = time.time()
  for ci, (g, f) in enumerate(cells):
    gi, fi = AUDIT_GROUPS.index(g), AUDIT_FAMILIES.index(f)
    for ri, rep in enumerate(reps):
      e, q, v, ag, s = make_unit(g, gi, f, fi, rep, batch)
      e = dict(e); e["reward_noise"] = float(e["reward_noise"])   # original static path
      for r, rp in enumerate(rules):
        vals, _ = eval_discovered(rp, mem, ag, e, q, v, rule_episodic, inner_steps=K, seed=s)
        out[r, ci, ri] = vals[-1][2]
  return out, time.time() - t0


# ---------------------------------------------------------------- paired analysis
def paired(grid, ref=0, metric="final"):
  """Per-cell paired, cell-normalised improvement of each rule vs `ref`.

  delta[r, c] = mean_rep(reg_ref - reg_r) / mean_rep(reg_ref)   (positive = rule r better)
  Also per-unit deltas (normalised by the cell mean of the reference) for sign/Wilcoxon tests."""
  m = grid.metrics[metric]
  base = np.nanmean(m[ref], axis=-1)                    # [C]
  scale = np.where(np.abs(base) > 1e-6, base, np.nan)
  unit = (m[ref][None] - m) / scale[None, :, None]      # [R, C, reps]
  cell = np.nanmean(unit, axis=-1)                      # [R, C]
  worst = (np.nanmax(m[ref], -1)[None] - np.nanmax(m, -1)) / scale[None]
  return {"cell": cell, "unit": unit, "worst_seed": worst, "scale": base}


def seeds_needed(unit_deltas, effect=0.05, alpha=0.05, power=0.8):
  """Paired units needed to detect a mean normalised regret difference `effect` (two-sided)."""
  from scipy.stats import norm
  sd = float(np.nanstd(unit_deltas, ddof=1))
  z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
  if not np.isfinite(sd):  # fewer than 2 finite units: no spread estimate
    return {"unit_sd": sd, "units": None}
  return {"unit_sd": sd, "units": int(np.ceil((z * sd / effect) ** 2))}


def main():
  from nanodisco import compilecache
  compilecache.enable_if_unset()  # bitwise-neutral; ND_COMPILE_CACHE=0 opts out
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("rules", nargs="+", help="pkl[:key]; first is the reference")
  ap.add_argument("--reps", type=int, default=1)
  ap.add_argument("--groups", default=",".join(AUDIT_GROUPS))
  ap.add_argument("--families", default=",".join(AUDIT_FAMILIES))
  ap.add_argument("--K", type=int, default=150)
  ap.add_argument("--chunk", type=int, default=6)
  ap.add_argument("--contrast-dir", type=int, default=None)
  ap.add_argument("--iter-reads", type=int, default=1)
  ap.add_argument("--bench-seq", action="store_true", help="also time the sequential fval path on group 1")
  ap.add_argument("--json", default=None)
  a = ap.parse_args()
  set_flags(True, a.iter_reads, contrast_dir=a.contrast_dir)
  rules = [load_rule(s)[0] for s in a.rules]
  groups, fams = a.groups.split(","), a.families.split(",")
  grid = run_grid(rules, groups, fams, reps=range(a.reps), K=a.K, chunk=a.chunk, log=True)
  n_rc = len(rules) * len(grid.cells) * a.reps
  print(f"grid: {len(rules)} rules x {len(grid.cells)} cells x {a.reps} reps in {grid.seconds:.1f}s "
        f"({grid.seconds / n_rc:.2f}s per rule-cell-rep, {grid.compiles} compiles)")
  res = {"rules": a.rules, "seconds": grid.seconds, "compiles": grid.compiles, "per_rule_unit_s": grid.seconds / n_rc}
  for r in range(1, len(rules)):
    for metric in ("final", "late", "auc"):
      p = paired(grid, 0, metric)
      c = p["cell"][r]
      print(f"rule{r} vs ref [{metric:5s}] mean cell delta {np.nanmean(c):+.4f}  wins {int(np.sum(c > 0))}/{len(c)}"
            + (f"  worst-seed delta {np.nanmean(p['worst_seed'][r]):+.4f}" if metric == "final" else ""))
    sn = seeds_needed(paired(grid, 0, "final")["unit"][r])
    print(f"rule{r}: per-unit sd {sn['unit_sd']:.3f} -> {sn['units']} paired units for 5% @ a=.05, power .8")
    res[f"rule{r}"] = {"cell_delta_final": paired(grid, 0, "final")["cell"][r].tolist(), **sn}
  if a.bench_seq:
    g1 = groups[:1]
    sub = run_grid(rules, g1, fams, reps=range(a.reps), K=a.K, chunk=a.chunk)   # warm, same shapes
    seq, ts = run_sequential(rules, g1, fams, range(a.reps), K=a.K)
    nn = len(rules) * len(fams) * a.reps
    print(f"[{g1[0]}] vmapped warm {sub.seconds / nn:.2f}s/rule-cell-rep vs sequential {ts / nn:.2f}s "
          f"(x{ts / max(sub.seconds, 1e-9):.2f}); max |final diff| {np.nanmax(np.abs(seq - sub.metrics['final'])):.3g}")
    res["bench_seq"] = {"vmapped_s": sub.seconds / nn, "sequential_s": ts / nn}
  if a.json:
    json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
  main()
