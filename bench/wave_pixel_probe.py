"""Post-wave pixel/bsuite probe through the compile-once suite (drop-in for the chain heredoc).

  python bench/wave_pixel_probe.py ARTIFACT OUT_JSON [--inner 400] [--key-ema 1] [--iter-reads 1]
         [--envs "Freeway-MinAtar:0,1;Breakout-MinAtar:0,1;Asterix-MinAtar:0;SpaceInvaders-MinAtar:0;MemoryChain-bsuite:0"]
         [--workers 2]

The *_chain.sh templates inline a loop of nanodisco_pixel_bench.run_bench calls: one eager
re-trace + compile per (env, seed), in-loop greedy-eval conds, envs serial.  This runs the
same probe through nanodisco.suite.run_suite in exact mode (seeds via lax.map, snapshot
validation, legacy eval key 999, ND_SUITE_WORKERS envs in flight): every per-seed curve is
bitwise run_bench's (throughput_log §39, §53), so the printed lines and the JSON
({env}_{seed}: {final: mean of last 4 greedy returns, peak}) are unchanged.
ND_SUITE_FAST=1 selects the vmapped (not bitwise) GPU path.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys


def _suite_default_exact():
  # ND_SUITE_FAST unset: exact on CPU, fast (vmapped seeds) on GPU; see nanodisco.suite.default_exact
  from nanodisco.suite import default_exact
  return default_exact()


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

DEFAULT_ENVS = "Freeway-MinAtar:0,1;Breakout-MinAtar:0,1;Asterix-MinAtar:0;SpaceInvaders-MinAtar:0;MemoryChain-bsuite:0"


def parse_envs(spec):
  out = []
  for item in spec.split(";"):
    name, seeds = item.split(":")
    out.append((name.strip(), tuple(int(s) for s in seeds.split(","))))
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("artifact")
  ap.add_argument("out_json")
  ap.add_argument("--inner", type=int, default=400)
  ap.add_argument("--key-ema", type=int, default=1)
  ap.add_argument("--iter-reads", type=int, default=1)
  ap.add_argument("--envs", default=DEFAULT_ENVS)
  ap.add_argument("--workers", type=int, default=int(os.environ.get("ND_SUITE_WORKERS", "2")))
  a = ap.parse_args()

  import nanodisco.compilecache as cc
  cc.enable_if_unset()
  from nanodisco import rule_episodic, suite
  rule_episodic.KEY_EMA = bool(a.key_ema)
  rule_episodic.ITER_READS = a.iter_reads
  d = pickle.load(open(a.artifact, "rb"))
  # what the chain heredoc pickles for run_bench: rule + memconfig only
  art = {"rule": d.get("best_rule") or d["rule"], "memconfig": d["memconfig"]}
  envs = parse_envs(a.envs)
  exact = _suite_default_exact()

  results = {}
  by_seeds = {}
  for name, seeds in envs:
    by_seeds.setdefault(seeds, []).append(name)
  for seeds, names in by_seeds.items():
    res = suite.run_suite(names, art, seeds=seeds, workers=a.workers, inner_steps=a.inner, exact=exact)
    for name in names:
      if isinstance(res[name], Exception):
        raise res[name]
      results[name] = res[name]

  out = {}
  for name, seeds in envs:  # report in the template's env/seed order
    for seed, r in zip(seeds, results[name]):
      vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
      out[f"{name}_{seed}"] = {"final": sum(vals[-4:]) / 4, "peak": max(vals)}
      print(name, seed, "final", round(sum(vals[-4:]) / 4, 4), "peak", round(max(vals), 4), flush=True)
  json.dump(out, open(a.out_json, "w"))
  print("PIXELSUB PROBE DONE", flush=True)


if __name__ == "__main__":
  main()
