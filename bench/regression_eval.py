"""Versioned regression evaluation for NanoDisco artifacts.

Reproduces the headline finite-MDP validation: exact modal episodic regret on
deterministic/stochastic/noisy heldout procedural MDPs versus tuned REINFORCE
and no-learning baselines, across multiple seeds.

Usage: python bench/regression_eval.py [artifact.pkl] [seeds...]
"""
from __future__ import annotations

import sys
import time
import pickle
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic
from nanodisco.discovery.evaluate import make_env, eval_discovered, eval_pg
from nanodisco import mdps


def load_artifact(path):
  d = pickle.load(open(path, "rb"))
  return d["rule"], d.get("memconfig", {"value_dim": 64, "slots": 512}), d["agents"]["default"]


def initial_memory(memconfig, batch):
  return rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                      value_dim=memconfig.get("value_dim", 64),
                                      slots=memconfig.get("slots", 512))


def run_suite(artifact="artifacts/nanodisco_rule_v1.pkl", seeds=(50001, 50002, 50003),
              inner_steps=150, kinds=("det", "stoch", "noisy")):
  rp, memconfig, agent = load_artifact(artifact)
  rows = {}
  for kind in kinds:
    nano, pg, nol = [], [], []
    for seed in seeds:
      env = make_env(kind, seed)
      qtab, vtab = mdps.q_tables(env, gamma=0.99)
      qtab, vtab = jnp.array(qtab), jnp.array(vtab)
      mem = initial_memory(memconfig, env["batch_size"])
      vals, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic,
                                inner_steps=inner_steps, seed=seed % 1000)
      nano.append(float(vals[-1][2]))
      pgv = eval_pg(agent, env, qtab, vtab, inner_steps=inner_steps, seed=seed % 1000)
      pg.append(float(pgv[-1][2]))
      from nanodisco.mdp_validate import modal_returns
      mr = modal_returns(agent, env, env["num_actions"], 64)
      nol.append(float(np.mean(np.array(vtab)[:, 0, :] - np.array(mr))))
    rows[kind] = (nano, pg, nol)
    print(f"{kind}: nano {np.mean(nano):.2f} {nano} | pg {np.mean(pg):.2f} | nolearn-scale {np.mean(nol):.2f}", flush=True)
  return rows


if __name__ == "__main__":
  art = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v1.pkl"
  seeds = tuple(int(x) for x in sys.argv[2:]) or (50001, 50002, 50003)
  t0 = time.time()
  rows = run_suite(art, seeds)
  print(f"total {time.time() - t0:.0f}s")
