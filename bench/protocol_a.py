"""Protocol A for the final breadth benchmark (opt-in; the legacy final_bench path is unchanged).

Design (from the R23 benchmark analysis):
  * live envs only: the 5 envs that were constant across every rule (CartPole,
    Acrobot, MountainCar, SimpleBandit, DiscountingChain) are dropped, and
    Seaquest-MinAtar / FrozenLake-misc are excluded because gymnax 0.0.9 does
    not register them (they can still be requested explicitly; they then
    produce a loud ERROR row);
  * Neyman-style seed allocation: 4 paired seeds per live env, 2 on MNISTBandit;
  * a FRESH seed block per round, seed = 1000*round + k, shared by every rule
    benched in that round (common random numbers: same env reset key, agent
    init, rollout keys and eval key for every rule at a given (env, seed));
  * a fresh eval key per seed (legacy uses PRNGKey(999) for every seed);
  * output = paired per-seed differences vs a baseline rule with a
    bootstrap-over-seeds percentile CI.

Not part of protocol A: any inner_steps truncation (64k truncation is NOT
validated; the default inner_steps stays 400 as in the legacy bench).
"""
from __future__ import annotations

import json
import os
import sys
import time


def _suite_default_exact():
  # ND_SUITE_FAST unset: exact on CPU, fast (vmapped seeds) on GPU; see nanodisco.suite.default_exact
  from nanodisco.suite import default_exact
  return default_exact()


import numpy as np

DEAD_ENVS = ["DiscountingChain-bsuite", "SimpleBandit-bsuite", "CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
UNAVAILABLE_ENVS = ["Seaquest-MinAtar", "FrozenLake-misc"]  # not registered in gymnax 0.0.9
LIVE_ENVS = ["Breakout-MinAtar", "Asterix-MinAtar", "Freeway-MinAtar", "SpaceInvaders-MinAtar",
             "Catch-bsuite", "DeepSea-bsuite", "MemoryChain-bsuite", "UmbrellaChain-bsuite",
             "MNISTBandit-bsuite", "FourRooms-misc"]
SEEDS_PER_ENV = {e: 4 for e in LIVE_ENVS}
SEEDS_PER_ENV["MNISTBandit-bsuite"] = 2
DEFAULT_INNER_STEPS = 400


def seed_block(round_: int, n: int) -> list[int]:
  """Fresh CRN seed block for a round: 1000*round + k, k < n (n <= 1000)."""
  if not 0 <= n <= 1000:
    raise ValueError("at most 1000 seeds per round")
  return [1000 * int(round_) + k for k in range(n)]


def eval_seed_for(seed: int) -> int:
  """Per-seed eval key.  The eval stream uses keys eval_seed and eval_seed + 1."""
  return 7_000_001 + 2 * int(seed)


def _score(curve):
  vals = [v for _, v, _ in curve]
  return float(sum(vals[-4:]) / 4), float(max(vals))


def _n_seeds(env, seeds_per_env):
  if isinstance(seeds_per_env, dict):
    return seeds_per_env.get(env, SEEDS_PER_ENV.get(env, 4))
  if seeds_per_env:
    return int(seeds_per_env)
  return SEEDS_PER_ENV.get(env, 4)


def bench_rule(artifact, round_, envs=None, seeds_per_env=None, inner_steps=DEFAULT_INNER_STEPS,
               fresh_eval_key=True, log=print, engine=None):
  """Bench one artifact under protocol A.  Returns a JSON-able dict.

  engine="suite" (default; ND_PROTOA_ENGINE overrides): all seeds of an env in
    one compiled program (nanodisco.suite.run_bench_seeds, exact mode: same
    per-seed numbers as run_bench, bitwise on CPU), one compile per env instead
    of one per seed.  ND_SUITE_WORKERS (default 2) envs in flight (run_suite: one
    compiling while another executes; results identical).  Per-seed "wall" is
    the env program's compile + exec / n seeds.  A failing env records an error
    row for each of its seeds.
  engine="legacy": one run_bench call per seed.
  """
  engine = engine or os.environ.get("ND_PROTOA_ENGINE", "suite")
  if engine not in ("suite", "legacy"):
    raise ValueError(f"unknown protocol A engine {engine!r}")
  envs = list(envs or LIVE_ENVS)
  runs = {}

  def record(env, seed, r, wall):
    key = f"{env}|{seed}"
    fin, peak = _score(r["curve_interactions_greedyreturn"])
    runs[key] = {"final": fin, "peak": peak, "wall": wall, "tput": r.get("throughput_trans_s")}
    log(f"[protoA] {os.path.basename(str(artifact))} {env} s{seed}: final {fin:.4f} peak {peak:.4f} "
        f"wall {wall:.0f}s")

  def fail(env, seed, ex):
    runs[f"{env}|{seed}"] = {"error": f"{type(ex).__name__}: {str(ex)[:200]}"}
    log(f"[protoA] FAIL {env} s{seed}: {runs[f'{env}|{seed}']['error']}")

  if engine == "suite":
    import pickle
    from nanodisco import rule_episodic, suite
    try:  # as in the legacy engine, a bad artifact gives error rows (not an exception)
      art = pickle.load(open(artifact, "rb")) if isinstance(artifact, str) else artifact
      rule_episodic.apply_artifact_arch(art)
    except Exception as ex:
      for env in envs:
        for seed in seed_block(round_, _n_seeds(env, seeds_per_env)):
          fail(env, seed, ex)
      envs_run = []
    else:
      envs_run = envs
    workers = int(os.environ.get("ND_SUITE_WORKERS", "2"))
    by_n = {}
    for env in envs_run:  # run_suite takes one seed list: group envs by seed count
      by_n.setdefault(_n_seeds(env, seeds_per_env), []).append(env)
    for n, group in by_n.items():
      seeds = seed_block(round_, n)
      evs = [eval_seed_for(s) for s in seeds] if fresh_eval_key else None
      t_start = time.time()

      def on_result(env, res, seeds=seeds, t_start=t_start):
        if isinstance(res, Exception):  # loud: recorded as error rows, never dropped
          for seed in seeds:
            fail(env, seed, res)
          return
        # envs overlap (one compiling while another executes): per-seed wall is the
        # program's own exec + compile from run_bench_seeds, amortised over seeds
        for seed, r in zip(seeds, res):
          try:
            record(env, seed, r, r["wall_time_s"])
          except Exception as ex:
            fail(env, seed, ex)

      # ND_SUITE_FAST=1: rule-as-argument + vmapped seeds (for GPU; float rounding
      # differs from run_bench, seed distribution unchanged), as in final_bench.
      suite.run_suite(group, art, seeds=tuple(seeds), workers=workers, on_result=on_result,
                      inner_steps=inner_steps, eval_seeds=evs,
                      exact=_suite_default_exact())
    runs = {f"{e}|{s}": runs[f"{e}|{s}"] for e in envs for s in seed_block(round_, _n_seeds(e, seeds_per_env))}
  else:
    from nanodisco_pixel_bench import run_bench
    for env in envs:
      seeds = seed_block(round_, _n_seeds(env, seeds_per_env))
      evs = [eval_seed_for(s) for s in seeds] if fresh_eval_key else None
      for i, seed in enumerate(seeds):
        t0 = time.time()
        try:
          r = run_bench(env, artifact=artifact, inner_steps=inner_steps, seed=seed,
                        eval_seed=None if evs is None else evs[i])
          record(env, seed, r, time.time() - t0)
        except Exception as ex:
          fail(env, seed, ex)
  return {"protocol": "A", "artifact": artifact, "round": int(round_), "inner_steps": int(inner_steps),
          "fresh_eval_key": bool(fresh_eval_key), "engine": engine,
          "suite_fast": engine == "suite" and (not _suite_default_exact()), "envs": envs, "runs": runs}


def _by_env(result, metric):
  d = {}
  for k, v in result["runs"].items():
    env, seed = k.rsplit("|", 1)
    d.setdefault(env, {})[int(seed)] = v.get(metric) if "error" not in v else None
  return d


def paired_table(results: dict, baseline: str, metric="final", n_boot=10000, rng_seed=0, alpha=0.05):
  """Paired differences (rule - baseline) per env, bootstrap over seeds.

  results: {rule_name: bench_rule(...) output}.  Only seeds present without
  error for BOTH rules are paired.  Returns a list of row dicts, one per
  (rule, env), plus an aggregate row per rule: mean over envs of the paired
  difference divided by a per-env scale (SD of all non-error scores of that
  env, across rules and seeds; held fixed, not resampled), bootstrapped by
  resampling seeds independently within each env.  Envs with zero scale are
  excluded from the aggregate.
  """
  rng = np.random.default_rng(rng_seed)
  modes = {name: (r.get("engine", "legacy"), bool(r.get("suite_fast", False))) for name, r in results.items()}
  if len(set(modes.values())) > 1:  # exact suite == legacy bitwise; fast mode rounds differently
    fast = {n for n, m in modes.items() if m[1]}
    if fast and len(fast) < len(modes):
      print(f"WARNING paired_table: rules benched in different execution modes {modes}; "
            "ND_SUITE_FAST rounds differently, so per-seed pairing is not exact CRN", file=sys.stderr, flush=True)
  base = _by_env(results[baseline], metric)
  allsc = {}
  for res in results.values():
    for env, sd in _by_env(res, metric).items():
      allsc.setdefault(env, []).extend(x for x in sd.values() if x is not None)
  scale = {e: (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) for e, v in allsc.items()}
  lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
  rows = []
  for name, res in results.items():
    if name == baseline:
      continue
    cur = _by_env(res, metric)
    agg_boot, agg_point, agg_envs = None, 0.0, 0
    for env in sorted(set(base) | set(cur)):
      b, c = base.get(env, {}), cur.get(env, {})
      seeds = sorted(s for s in set(b) & set(c) if b[s] is not None and c[s] is not None)
      n_err = sum(1 for s in set(b) | set(c) if b.get(s) is None or c.get(s) is None)
      row = {"rule": name, "env": env, "n": len(seeds), "n_err": n_err}
      if not seeds:
        row.update(error=True)
        rows.append(row)
        continue
      d = np.array([c[s] - b[s] for s in seeds])
      idx = rng.integers(0, len(d), size=(n_boot, len(d)))
      boots = d[idx].mean(axis=1)
      row.update(base=float(np.mean([b[s] for s in seeds])), rule_mean=float(np.mean([c[s] for s in seeds])),
                 diff=float(d.mean()), lo=float(np.percentile(boots, lo_q)), hi=float(np.percentile(boots, hi_q)))
      rows.append(row)
      if scale.get(env, 0.0) > 0:
        agg_point += d.mean() / scale[env]
        agg_boot = boots / scale[env] if agg_boot is None else agg_boot + boots / scale[env]
        agg_envs += 1
    if agg_envs:
      agg_boot = agg_boot / agg_envs
      rows.append({"rule": name, "env": "AGGREGATE(norm)", "n": agg_envs, "n_err": 0, "base": None,
                   "rule_mean": None, "diff": float(agg_point / agg_envs),
                   "lo": float(np.percentile(agg_boot, lo_q)), "hi": float(np.percentile(agg_boot, hi_q))})
  return rows


def format_table(rows, baseline, metric="final"):
  out = [f"Paired {metric} difference vs baseline `{baseline}` (rule - baseline), 95% bootstrap-over-seeds CI",
         "", "| Rule | Env | n seeds | Baseline | Rule | Diff | 95% CI | Sign |", "|---|---|---|---|---|---|---|---|"]
  for r in rows:
    if r.get("error"):
      out.append(f"| {r['rule']} | {r['env']} | 0 | **ERROR** ({r['n_err']} failed runs) | — | — | — | — |")
      continue
    sign = "+" if r["lo"] > 0 else ("-" if r["hi"] < 0 else "0")
    fmt = lambda x: "—" if x is None else f"{x:.4f}"
    err = f" ({r['n_err']} err)" if r["n_err"] else ""
    out.append(f"| {r['rule']} | {r['env']} | {r['n']}{err} | {fmt(r['base'])} | {fmt(r['rule_mean'])} | "
               f"{r['diff']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {sign} |")
  return "\n".join(out)


def _parse(argv):
  import argparse
  ap = argparse.ArgumentParser(description="final_bench protocol A")
  ap.add_argument("artifact")
  ap.add_argument("tag")
  ap.add_argument("--protocol", choices=["A"], required=True)
  ap.add_argument("--round", type=int, required=True, help="seed block 1000*round + k (use a new round each time)")
  ap.add_argument("--inner-steps", type=int, default=DEFAULT_INNER_STEPS)
  ap.add_argument("--envs", default=None, help="comma list (default: protocol A live envs)")
  ap.add_argument("--seeds-per-env", type=int, default=None, help="override Neyman allocation")
  ap.add_argument("--legacy-eval-key", action="store_true", help="use the fixed PRNGKey(999) eval key")
  ap.add_argument("--engine", choices=["suite", "legacy"], default=None,
                  help="suite (default): one compiled program per env; legacy: run_bench per seed")
  return ap.parse_args(argv)


def final_bench_cli(argv):
  a = _parse(argv)
  envs = a.envs.split(",") if a.envs else None
  res = bench_rule(a.artifact, a.round, envs, a.seeds_per_env, a.inner_steps,
                   fresh_eval_key=not a.legacy_eval_key, log=lambda m: print(m, flush=True),
                   engine=a.engine)
  path = f"bench/finalbench_{a.tag}_protoA.json"
  json.dump(res, open(path, "w"), indent=1)
  n_err = sum(1 for v in res["runs"].values() if "error" in v)
  if n_err:
    print(f"WARNING: {n_err} protocol-A run(s) FAILED", file=sys.stderr, flush=True)
  print(f"PROTOCOL A DONE -> {path}", flush=True)
  return 0
