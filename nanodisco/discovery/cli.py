"""Command-line discovery pipeline entry points.

Usage:
  python -m nanodisco.discovery.cli eval CHECKPOINT [rule_module] [agent_pkl] [K]
  python -m nanodisco.discovery.cli bench CHECKPOINT [agent_pkl]
  python -m nanodisco.discovery.cli package CHECKPOINT OUT_PKL
  python -m nanodisco.discovery.cli discover OUT_PKL [bootstrap_steps] [cma_iters]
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
  elif cmd == "discover":
    # end-to-end: oracle bootstrap then blackbox CMA refinement, then package.
    import importlib
    from nanodisco import agent as compact_agent
    from nanodisco.discovery.oracle_bootstrap import oracle_bootstrap
    from nanodisco.discovery.blackbox_cma import cma_refine
    from nanodisco.discovery.package import package
    out = sys.argv[2] if len(sys.argv) > 2 else "discovered_rule.pkl"
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 120
    ri = importlib.import_module("nanodisco.rule_episodic")
    key = jax.random.PRNGKey(0)
    memconfig = {"value_dim": 64, "slots": 512}
    agent_params = compact_agent.init_params(key, 17, 4, hidden=64, latent=8, rank=8,
                                             torso=(48,), key_dim=32, key_mode=3)
    rule_params = ri.init_params(jax.random.PRNGKey(1), 24, latent=8, hidden=64, memory=12, rank=32,
                                 key_dim=64, value_dim=64, slots=512, key_input_dim=64, state_key_dim=32)
    env = mdps.init(64, num_states=16, num_actions=4, horizon=20, obs_dim=16, seed=44)
    qtab, _ = mdps.q_tables(env)
    print("stage 1: oracle bootstrap", flush=True)
    res, info = oracle_bootstrap(ri, agent_params, rule_params, memconfig,
                                          env=env, qtab=qtab, steps=steps, hidden=64)
    print("stage 2: blackbox cma refinement", flush=True)
    best = res["rule"] if isinstance(res, dict) else res
    result, history = cma_refine(ri, best, agent_params, memconfig, iters=iters, mixed=True,
                                 pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1],
                                 out_path="/tmp/nanodisco_discover_ckpt.pkl")
    print("stage 3: packaging", flush=True)
    package("/tmp/nanodisco_discover_ckpt.pkl", out)
    print("discovered rule packaged at", out)
  else:
    print("unknown command", cmd)


if __name__ == "__main__":
  main()
