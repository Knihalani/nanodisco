"""Deployment runtime for a packaged NanoDisco artifact.

Loads rule + agent + memory config and runs fused on-device inner training on
any jittable environment with the (rng, state, action) -> (state, obs, reward,
terminal) step interface.  The produced rule is causal and deployment-faithful:
it consumes only rollout observations, actions, rewards and terminals.
"""
from __future__ import annotations

import pickle
import importlib
import jax
import jax.numpy as jnp

from nanodisco import agent as compact_agent, meta_train
from nanodisco.core import Adam


def load_artifact(path):
  d = pickle.load(open(path, "rb"))
  if d.get("format") == "nanodisco-rule-v1":
    return d
  # raw pipeline checkpoints are loadable too
  return {"rule": d.get("best_rule", d.get("rule")), "agents": {"default": d["agent"]},
          "memconfig": d.get("memconfig", {}), "rule_module": "nanodisco.rule_v15"}


def make_inner_trainer(artifact, env_step, num_actions, obs_agent="default",
                       inner_lr=1e-2, validation_fn=None, val_dim=1, memory_overrides=None):
  """Build a jittable inner-training scan for the given environment dynamics."""
  rule_mod = importlib.import_module(artifact.get("rule_module", "nanodisco.rule_episodic"))
  rp = artifact["rule"]
  ap0 = artifact["agents"][obs_agent]
  hidden = int(ap0["gru_h"]["w"].shape[0])
  memconfig = dict(artifact.get("memconfig", {}) or {})
  if memory_overrides:
    memconfig.update(memory_overrides)

  def run(batch_size, horizon, inner_steps, es, obs, rngs, memconfig=memconfig, rule_params=None,
          agent_params=None):
    # Pass rule_params / agent_params as (jit) ARGUMENTS to reuse one compiled
    # program across artifacts and seeds; the defaults close over the artifact's
    # values, which inlines them as constants (one compile per artifact).
    rp = artifact["rule"] if rule_params is None else rule_params
    ap0 = artifact["agents"][obs_agent] if agent_params is None else agent_params
    ce_kw = rule_mod.ce_memconfig(ap0, num_actions) if hasattr(rule_mod, "ce_memconfig") else {}
    rm = rule_mod.initial_memory(12, batch_size, **memconfig, **ce_kw)
    h0 = compact_agent.initial_state(batch_size, hidden)
    if validation_fn is not None:
      return meta_train.scan_online_inner_updates_adam_curve_vec(
          ap0, Adam.init(ap0), rp, rm, env_step, es, obs, h0, rngs, num_actions, hidden,
          inner_lr, validation_fn, val_dim=val_dim, y_cost=0.0, z_cost=0.0,
          inner_backprop=False, rule_impl=rule_mod, validation_stride=max(1, inner_steps // 15))
    return meta_train.scan_online_inner_updates_adam(
        ap0, Adam.init(ap0), rp, rm, env_step, es, obs, h0, rngs, num_actions, hidden,
        inner_lr, y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_mod)
  return run
