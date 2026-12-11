"""Heterogeneous-group regression evaluation for NanoDisco artifacts.

Exact modal episodic regret across structurally diverse heldout finite-MDP
groups (variable states/actions/horizon, six reward/transition families) versus
tuned REINFORCE and no-learning baselines with matched fresh agents.

Usage: python bench/regression_eval_groups.py [artifact.pkl] [seed]
"""
from __future__ import annotations

import sys
import time
import pickle
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import mdps, rule_episodic
from nanodisco.envgroups import GROUP_CONFIGS, FAMILIES, make_one_env, init_agent_for_group
from nanodisco.discovery.evaluate import eval_discovered, eval_pg
from nanodisco.mdp_validate import modal_returns


def eval_env(rp, memconfig, agent, env, inner_steps=150, seed=0, rule_impl=rule_episodic):
  qtab, vtab = mdps.q_tables(env, gamma=0.99)
  qtab, vtab = jnp.array(qtab), jnp.array(vtab)
  mem = rule_impl.initial_memory(memory=12, batch_size=env["batch_size"], key_dim=64,
                                 value_dim=memconfig.get("value_dim", 64),
                                 slots=memconfig.get("slots", 512))
  vals, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_impl,
                            inner_steps=inner_steps, seed=seed)
  return vals


def run_suite(artifact="artifacts/nanodisco_rule_v1.pkl", seed=50001, batch=24,
              families=FAMILIES, inner_steps=150, verbose=True):
  d = pickle.load(open(artifact, "rb"))
  rp = d["rule"]
  memconfig = d.get("memconfig", {"value_dim": 64, "slots": 512})
  table = {}
  for g in GROUP_CONFIGS:
    agent = init_agent_for_group(g, seed=100, hidden=64, obs_dim=17)
    for fi, fam in enumerate(families):
      env = make_one_env(fam, seed + 31 * fi + 7 * len(g["name"]), batch,
                         g["num_states"], g["num_actions"], g["horizon"])
      qtab, vtab = mdps.q_tables(env, gamma=0.99)
      vals = eval_env(rp, memconfig, agent, env, inner_steps=inner_steps, seed=seed % 1000)
      nano = float(vals[-1][2])
      pgv = eval_pg(agent, env, jnp.array(qtab), jnp.array(vtab), inner_steps=inner_steps, seed=seed % 1000)
      pg = float(pgv[-1][2])
      mr0 = modal_returns(agent, env, g["num_actions"], 64)
      nol = float(np.mean(np.array(vtab)[:, 0, :] - np.array(mr0)))
      table[(g["name"], fam)] = (nano, pg, nol)
      if verbose:
        print(f"{g['name']:10s} {fam:12s} nano {nano:5.2f} | pg {pg:5.2f} | nolearn {nol:5.2f}", flush=True)
  nanos = [v[0] / v[2] for v in table.values() if v[2] > 1e-9]
  pgs = [v[1] / v[2] for v in table.values() if v[2] > 1e-9]
  print(f"\nnormalised regret (fraction of no-learning scale): nano {np.mean(nanos):.3f} pg {np.mean(pgs):.3f}")
  nano_raw = [v[0] for v in table.values()]
  pg_raw = [v[1] for v in table.values()]
  print(f"raw means: nano {np.mean(nano_raw):.2f} pg {np.mean(pg_raw):.2f}")
  wins = sum(1 for v in table.values() if v[0] < v[1])
  print(f"nano beats pg in {wins}/{len(table)} group-family cells")
  return table


if __name__ == "__main__":
  art = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v1.pkl"
  seed = int(sys.argv[2]) if len(sys.argv) > 2 else 50001
  t0 = time.time()
  run_suite(art, seed)
  print(f"total {time.time() - t0:.0f}s")
