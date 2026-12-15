"""Deploy-suite wall A/B: exact path (seeds via lax.map) vs ND_SUITE_FAST (vmapped seeds, rule as argument).

  python bench/suite_ab.py [--envs Breakout-MinAtar,Asterix-MinAtar,Catch-bsuite,CartPole-v1] [--seeds 8]
                           [--inner 400] [--workers 1] [--modes exact,fast] [--rounds 2] [--artifact artifacts/nanodisco_rule_v2.pkl]

Prints one SUITE_AB line per (round, mode) with wall, per-env exec/compile seconds, and a hash of the curves,
plus the max |final| difference between modes (fast is rounding class; exact must match across rounds).
Run on the target device; on a launch-bound GPU the vmapped seeds should be several times faster.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
os.chdir(ROOT)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--envs", default="Breakout-MinAtar,Asterix-MinAtar,Catch-bsuite,CartPole-v1")
  ap.add_argument("--seeds", type=int, default=8)
  ap.add_argument("--inner", type=int, default=400)
  ap.add_argument("--workers", type=int, default=1)
  ap.add_argument("--modes", default="exact,fast")
  ap.add_argument("--rounds", type=int, default=2)
  ap.add_argument("--artifact", default="artifacts/nanodisco_rule_v2.pkl")
  a = ap.parse_args()
  import jax
  import nanodisco.compilecache as cc
  cc.enable()
  from nanodisco import rule_episodic
  rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1
  from nanodisco import suite
  envs = a.envs.split(",")
  print("device", jax.devices()[0], "jax", jax.__version__, flush=True)
  finals = {}
  for r in range(a.rounds):
    for mode in a.modes.split(","):
      timings, t0 = [], time.time()
      res = suite.run_suite(envs, a.artifact, seeds=range(a.seeds), workers=a.workers, inner_steps=a.inner,
                            timings=timings, exact=(mode == "exact"))
      wall = time.time() - t0
      h = hashlib.sha256()
      fin = {}
      for e in envs:
        if isinstance(res[e], Exception):
          fin[e] = None; continue
        for x in res[e]:
          h.update(repr(x["curve_interactions_greedyreturn"]).encode())
        last = [[v for _, v, _ in x["curve_interactions_greedyreturn"][-4:]] for x in res[e]]
        fin[e] = [sum(v) / len(v) if v else None for v in last]
      finals[(r, mode)] = fin
      per = {t["env"]: (round(t.get("exec_s", 0), 1), round(t.get("compile_s", 0), 1)) for t in timings}
      print("SUITE_AB", json.dumps({"round": r, "mode": mode, "wall": round(wall, 1), "exec_compile_s": per,
                                    "curve_sha": h.hexdigest()[:8],
                                    "errors": [e for e in envs if fin[e] is None]}), flush=True)
  modes = a.modes.split(",")
  if len(modes) == 2:
    d = []
    for e in envs:
      x, y = finals[(0, modes[0])][e], finals[(0, modes[1])][e]
      if x and y:
        pairs = [abs(p - q) for p, q in zip(x, y) if p is not None and q is not None]
        if pairs:
          d.append(max(pairs))
    print("SUITE_AB_DIFF max|final %s - %s| over envs/seeds: %s" % (modes[0], modes[1], max(d) if d else None), flush=True)


if __name__ == "__main__":
  main()
