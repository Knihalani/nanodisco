"""Deployment validation of a NanoDisco rule on Catch.

Online inner training of a fresh compact agent on vectorized Catch with the
discovered rule, tracking exact greedy-play return over inner updates.  Catch
episodes here are short (8 rows) so 300 inner updates of horizon-8 rollouts
cover ~19k interactions per lane; the curve is reported against cumulative
interactions for sample-efficiency comparison with the DiscoRL bakeoff.

Usage: python bench/catch_nano_eval.py [artifact.pkl] [seed]
"""
from __future__ import annotations

import sys
import time
import pickle
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import catch, agent as compact_agent, rule_episodic, meta_train
from nanodisco.core import Adam

ROWS = 8
COLS = 8
A = 3


def greedy_validation(env, num_actions=A, hidden=64, episodes=64):
  def vf(p):
    keys = jax.random.split(jax.random.PRNGKey(999), episodes)

    def one(k):
      es, obs, _, _ = catch.reset(jax.random.split(k)[0], {"batch_size": 1, "rows": env["rows"], "cols": env["cols"], "num_actions": num_actions})
      h = compact_agent.initial_state(1, hidden)

      def step(carry, _):
        es, obs, h = carry
        out, nh = compact_agent.forward(p, h, obs, num_actions)
        act = jnp.argmax(out["logits"], axis=-1).astype(jnp.int32)
        es2, obs2, r, term = catch.step(None, es, act, env)
        nh = jnp.where(term[:, None], jnp.zeros_like(nh), nh)
        return (es2, obs2, nh), r
      (_, _, _), rr = jax.lax.scan(step, (es, obs, h), jnp.arange(env["rows"]))
      return jnp.sum(rr)
    return jnp.mean(jax.vmap(one)(keys))[None]
  return vf


def run_catch(rp, agent, memconfig, seed=0, inner_steps=300, batch=64):
  HID = int(agent["gru_h"]["w"].shape[0])
  env = catch.init(batch, ROWS, COLS)

  def env_step(rng, state, action):
    return catch.step(rng, state, action, env)

  es, obs, _, _ = catch.reset(jax.random.PRNGKey(51000 + seed), env)
  h = compact_agent.initial_state(batch, HID)
  mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                     value_dim=memconfig.get("value_dim", 64),
                                     slots=memconfig.get("slots", 512))
  rngs = jax.random.split(jax.random.PRNGKey(52000 + seed), (inner_steps, ROWS))
  vf = greedy_validation({"rows": ROWS, "cols": COLS, "batch_size": batch, "num_actions": A}, hidden=HID)
  finals, vals = meta_train.scan_online_inner_updates_adam_curve_vec(
      agent, Adam.init(agent), rp, mem, env_step, es, obs, h,
      rngs, A, HID, 1e-2, vf, val_dim=1, y_cost=0.0, z_cost=0.0,
      inner_backprop=False, rule_impl=rule_episodic, validation_stride=15)
  vals = np.array(vals)[:, 0]
  interactions = (np.arange(vals.shape[0]) + 1) * ROWS * batch
  return vals, interactions


_CATCH_PROGS = {}


def run_catch_many(rp, agent, memconfig, seeds=(0, 1), inner_steps=300, batch=64):
  """run_catch for several seeds as ONE jitted program (seeds via lax.map, rule and
  agent as arguments): one compile instead of one eager scan compile per seed, and
  one dispatch.  Same per-seed computation as run_catch.  Returns [(vals, interactions)]."""
  from nanodisco.discovery.evaluate import _split_static, _join_static
  HID = int(agent["gru_h"]["w"].shape[0])
  rdyn, rst = _split_static(rp)
  from nanodisco.suite import _arch_flags  # module flags read at trace time must key the cache
  key = (rst, HID, int(inner_steps), int(batch), memconfig.get("value_dim", 64), memconfig.get("slots", 512),
         _arch_flags())
  prog = _CATCH_PROGS.get(key)
  if prog is None:
    env = catch.init(batch, ROWS, COLS)
    vf = greedy_validation({"rows": ROWS, "cols": COLS, "batch_size": batch, "num_actions": A}, hidden=HID)

    def env_step(rng, state, action):
      return catch.step(rng, state, action, env)

    def one(rdyn, agent, seed):
      rp_ = _join_static(rdyn, rst)
      es, obs, _, _ = catch.reset(jax.random.PRNGKey(51000 + seed), env)
      h = compact_agent.initial_state(batch, HID)
      mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                         value_dim=memconfig.get("value_dim", 64),
                                         slots=memconfig.get("slots", 512))
      rngs = jax.random.split(jax.random.PRNGKey(52000 + seed), (inner_steps, ROWS))
      _, vals = meta_train.scan_online_inner_updates_adam_curve_vec(
          agent, Adam.init(agent), rp_, mem, env_step, es, obs, h,
          rngs, A, HID, 1e-2, vf, val_dim=1, y_cost=0.0, z_cost=0.0,
          inner_backprop=False, rule_impl=rule_episodic, validation_stride=15)
      return vals[:, 0]

    prog = jax.jit(lambda rdyn, agent, seeds: jax.lax.map(lambda s: one(rdyn, agent, s), seeds))
    _CATCH_PROGS[key] = prog
  vals = np.array(prog(rdyn, agent, jnp.asarray(seeds, jnp.int32)))
  interactions = (np.arange(vals.shape[1]) + 1) * ROWS * batch
  return [(v, interactions) for v in vals]


if __name__ == "__main__":
  art = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v1.pkl"
  seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
  d = pickle.load(open(art, "rb"))
  rp = d["rule"]
  agent = d["agents"].get("catch")
  if agent is None:
    agent = compact_agent.init_params(jax.random.PRNGKey(5), ROWS * COLS, A, hidden=HID,
                                      latent=8, rank=8, torso=(64,), key_dim=32, key_mode=3)
  memconfig = d.get("memconfig", {"value_dim": 64, "slots": 512})
  t0 = time.time()
  vals, interactions = run_catch(rp, agent, memconfig, seed=seed)
  finite = np.isfinite(vals)
  for v, i in zip(vals[finite], interactions[finite]):
    print(f"interactions {i:7d} greedy {v:.3f}", flush=True)
  print(f"total {time.time() - t0:.0f}s")
