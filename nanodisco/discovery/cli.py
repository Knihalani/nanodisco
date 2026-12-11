"""Command-line discovery pipeline entry points.

Usage:
  python -m nanodisco.discovery.cli eval CHECKPOINT [rule_module] [agent_pkl] [K]
  python -m nanodisco.discovery.cli bench CHECKPOINT [agent_pkl]
  python -m nanodisco.discovery.cli package CHECKPOINT OUT_PKL
"""
from __future__ import annotations

import sys
import json
import pickle
import time
import numpy as np
import jax
import jax.numpy as jnp

from nanodisco import mdps


def _load(ckpt):
  d = pickle.load(open(ckpt, "rb"))
  return d, d.get("best_rule", d.get("rule"))


def main():
  cmd = sys.argv[1]
  if cmd == "package":
    from nanodisco.discovery.package import package
    package(sys.argv[2], sys.argv[3])
  elif cmd == "bench":
    import importlib
    from nanodisco.discovery.bench import bench_rule
    d, rp = _load(sys.argv[2])
    ri = importlib.import_module("nanodisco." + (sys.argv[4] if len(sys.argv) > 4 else "rule_episodic"))
    ap = pickle.load(open(sys.argv[3], "rb")) if len(sys.argv) > 3 else d["agent"]
    out = bench_rule(ri, rp, ap, d.get("memconfig", {"value_dim": 64, "slots": 512}))
    print("BENCHSUMMARY", json.dumps(out))
  else:
    print("unknown command", cmd)


if __name__ == "__main__":
  main()
