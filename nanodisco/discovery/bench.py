"""Throughput and memory benchmarks for discovered rules.

Measures fused rollout+update throughput (transitions/s), per-lane rule memory
footprint, and parameter counts at several batch sizes.
"""
from __future__ import annotations

import time
import json
import numpy as np
import jax
import jax.numpy as jnp

from nanodisco import mdps, agent as compact_agent, meta_train
from nanodisco.core import Adam


def nparams(x):
  return sum(int(np.prod(v.shape)) for v in jax.tree.leaves(x) if hasattr(v, "shape"))


def membytes(mem):
  return sum(int(np.prod(v.shape)) * np.dtype(v.dtype).itemsize for v in jax.tree.leaves(mem) if hasattr(v, "shape"))


def bench_rule(rule_impl, rule_params, agent_params, memconfig, inner_steps=100,
               batch_sizes=(64, 512, 2048), horizon=20, num_actions=4):
  out = {"rule_params": nparams(rule_params), "agent_params": nparams(agent_params),
         "memory_bytes_per_lane": membytes(rule_impl.initial_memory(12, 1, **memconfig))}
  rows = []
  for B in batch_sizes:
    env = mdps.init(B, num_states=16, num_actions=num_actions, horizon=horizon, obs_dim=16, seed=44)

    env_step = mdps.Stepper(env)  # also exposes noise/given_noise: rollout RNG hoisted out of the scan
    rm = rule_impl.initial_memory(12, B, **memconfig)
    rng = jax.random.PRNGKey(0)
    es, obs, _, _ = mdps.reset(rng, env)
    rngs = jax.random.split(jax.random.PRNGKey(1), (inner_steps, horizon))
    hid = int(agent_params["gru_h"]["w"].shape[0])
    args = (agent_params, Adam.init(agent_params), rule_params, rm, es, obs,
            compact_agent.initial_state(B, hid), rngs)

    def run(ap, os0, rp_, rm_, es_, obs_, h0_, rngs_):
      return meta_train.scan_online_inner_updates_adam(
          ap, os0, rp_, rm_, env_step, es_, obs_, h0_, rngs_, num_actions, hid, 1e-2,
          y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_impl)
    fn = jax.jit(run)
    res = fn(*args); jax.block_until_ready(res)
    t0 = time.time(); res = fn(*args); jax.block_until_ready(res); dt = time.time() - t0
    row = {"B": B, "updates": inner_steps, "seconds": dt, "updates_per_s": inner_steps / dt,
           "transitions_per_s": inner_steps * B * horizon / dt, "memory_mb": membytes(rm) / 1e6}
    rows.append(row)
    print(json.dumps(row), flush=True)
  out["throughput"] = rows
  return out
