"""Deployment throughput benchmark for a packaged artifact.

Measures fused rollout+update transitions/s at several batch sizes for the
shipped memory configuration, plus optional slot/dtype overrides for frontier
analysis.

Usage: python bench/throughput_bench.py [artifact.pkl] [--slots N] [--dtype bf16]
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
from nanodisco import mdps, agent as compact_agent, rule_episodic, meta_train
from nanodisco.core import Adam
from nanodisco.discovery.evaluate import make_env


def bench_config(rp, agent, memconfig, batch, inner_steps=30, seed=50001):
  env = make_env("det", seed, batch=batch)
  num_actions = env["num_actions"]
  hidden = int(agent["gru_h"]["w"].shape[0])
  horizon = env["horizon"]

  def env_step(rng, state, action):
    return mdps.step(rng, state, action, env)

  es, obs, _, _ = mdps.reset(jax.random.PRNGKey(43000), env)
  h = compact_agent.initial_state(batch, hidden)
  mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                     value_dim=memconfig.get("value_dim", 64),
                                     slots=memconfig.get("slots", 512),
                                     storage_dtype=memconfig.get("storage_dtype", jnp.float32))
  rngs = jax.random.split(jax.random.PRNGKey(42000), (inner_steps, horizon))

  def vf(p):
    return jnp.zeros((1,))

  scan = jax.jit(lambda carry, rr: meta_train.scan_online_inner_updates_adam_curve_vec(
      carry[0], carry[1], rp, carry[2], env_step, carry[3], carry[4], carry[5], rr,
      num_actions, hidden, 1e-2, vf, val_dim=1, y_cost=0.0, z_cost=0.0,
      inner_backprop=False, rule_impl=rule_episodic, validation_stride=inner_steps + 1))
  carry = (agent, Adam.init(agent), mem, es, obs, h)
  t0 = time.time()
  out = scan(carry, rngs)
  jax.block_until_ready(out)
  compile_t = time.time() - t0
  ts = []
  for _ in range(5):
    t0 = time.time()
    out = scan(carry, rngs)
    jax.block_until_ready(out)
    ts.append(time.time() - t0)
  best = min(ts)
  transitions = inner_steps * horizon * batch
  return transitions / best, compile_t, best


if __name__ == "__main__":
  art = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v1.pkl"
  slots = 512
  dtype = jnp.float32
  if "--slots" in sys.argv:
    slots = int(sys.argv[sys.argv.index("--slots") + 1])
  if "--dtype" in sys.argv:
    dtype = getattr(jnp, sys.argv[sys.argv.index("--dtype") + 1])
  d = pickle.load(open(art, "rb"))
  rp, agent = d["rule"], d["agents"]["default"]
  if "--iterreads" in sys.argv and "qrefine" not in rp:
    rp = dict(rp)
    rp["qrefine"] = {"w": jnp.zeros((129, 64), dtype=jnp.float32), "b": jnp.zeros((64,), dtype=jnp.float32)}
  memconfig = dict(d.get("memconfig", {"value_dim": 64, "slots": 512}))
  memconfig["slots"] = slots
  memconfig["storage_dtype"] = dtype
  print(f"memconfig {memconfig.get('value_dim')}/{slots} dtype {dtype}")
  for batch in (64, 512, 2048):
    try:
      tps, ct, bt = bench_config(rp, agent, memconfig, batch)
      print(f"B{batch}: {tps / 1e3:.0f}k transitions/s (compile {ct:.0f}s, step {bt * 1e3:.0f}ms)", flush=True)
    except Exception as e:
      print(f"B{batch}: FAILED {type(e).__name__}", flush=True)
