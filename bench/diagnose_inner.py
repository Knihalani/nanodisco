"""Diagnose the residual regret gap: optimization dynamics vs target quality.

Three measurements on heldout deterministic finite MDPs:
A. Shipped rule deployment, logging target-tracking loss + modal regret per step.
B. Oracle behavior-cloning ceiling: same agent/Adam/rollout dynamics, but targets
   are exact oracle greedy actions + exact action values (no learned rule).
   This is the ceiling of ANY target-regression update under these inner dynamics.
C. No-learning reference.

If B << A the rule targets are the bottleneck; if B ~= A the inner optimization
dynamics are the bottleneck and rule quality cannot help.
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
from nanodisco import mdps, agent as compact_agent, meta_train, rule_episodic
from nanodisco.core import Adam
rule_episodic.KEY_EMA = True
from nanodisco.mdp_validate import modal_returns
from nanodisco.discovery.evaluate import make_env


def regret_of(p, env, vtab, num_actions, hidden):
  mr = modal_returns(p, env, num_actions, hidden)
  return float(jnp.mean(jnp.array(vtab)[:, 0, :] - mr))


def oracle_bc_run(agent, env, qtab, vtab, inner_steps=150, lr=1e-2, seed=0):
  """Online deployment-identical loop, but supervised by exact oracle targets."""
  num_actions = env["num_actions"]
  hidden = int(agent["gru_h"]["w"].shape[0])
  batch = env["batch_size"]
  horizon = env["horizon"]

  def env_step(rng, state, action):
    return mdps.step(rng, state, action, env)

  es, obs, _, _ = mdps.reset(jax.random.PRNGKey(43000 + seed), env)
  h = compact_agent.initial_state(batch, hidden)
  qtab = jnp.asarray(qtab)

  def train_step(carry, rng):
    p, opt, es, obs, h = carry

    def loss_fn(p_inner):
      def rollout_step(c, k):
        es_t, obs_t, h_t = c
        out_t, nh = compact_agent.forward(p_inner, h_t, obs_t, num_actions)
        act = jax.random.categorical(k, out_t["logits"], axis=-1).astype(jnp.int32)
        es2, obs2, r, term = env_step(k, es_t, act)
        nh = jnp.where(term[:, None], jnp.zeros_like(nh), nh)
        return (es2, obs2, nh), (out_t, act, es_t[:, 0], es_t[:, 1], term)
      (es2, obs2, h2), traj = jax.lax.scan(rollout_step, (es, obs, h), jax.random.split(rng, horizon))
      outs, acts, st, tm, term = traj
      lane = jnp.arange(batch)[None, :]
      q = qtab[lane, tm, st]  # [T,B,A] exact action values at (state,time)
      oracle_a = jnp.argmax(q, axis=-1)
      logp = jax.nn.log_softmax(outs["logits"], axis=-1)
      ce = -jnp.take_along_axis(logp, oracle_a[..., None], axis=-1)[..., 0]
      alive = 1.0 - term.astype(jnp.float32)
      return jnp.mean(ce * alive), (es2, obs2, h2)
    (loss, (es2, obs2, h2)), g = jax.value_and_grad(loss_fn, has_aux=True)(p)
    g = compact_agent.freeze_key_grads(g)
    p, opt = Adam.update(p, g, opt, lr=lr)
    return (p, opt, es2, obs2, h2), (p, loss)

  scan_eval = jax.jit(lambda carry, rngs: jax.lax.scan(train_step, carry, rngs))
  rngs = jax.random.split(jax.random.PRNGKey(42000 + seed), inner_steps)
  carry = (agent, Adam.init(agent), es, obs, h)
  carry, (ps, losses) = scan_eval(carry, rngs)
  rows = []
  for i in range(0, inner_steps, 10):
    rows.append((i, regret_of(jax.tree.map(lambda x: x[i], ps), env, vtab, num_actions, hidden), float(losses[i])))
  rows.append((inner_steps - 1, regret_of(jax.tree.map(lambda x: x[-1], ps), env, vtab, num_actions, hidden), float(losses[-1])))
  return rows


def rule_run_tracked(rp, mem, agent, env, qtab, vtab, inner_steps=150, lr=1e-2, seed=0):
  """Shipped rule deployment logging the agent's target-tracking loss per step."""
  num_actions = env["num_actions"]
  hidden = int(agent["gru_h"]["w"].shape[0])
  batch = env["batch_size"]
  horizon = env["horizon"]

  def env_step(rng, state, action):
    return mdps.step(rng, state, action, env)

  es, obs, _, _ = mdps.reset(jax.random.PRNGKey(43000 + seed), env)
  h = compact_agent.initial_state(batch, hidden)

  def train_step(carry, rng):
    p, opt, es, obs, h, memory = carry

    def loss_fn(p_inner):
      def rollout_step(c, k):
        es_t, obs_t, h_t = c
        out_t, nh = compact_agent.forward(p_inner, h_t, obs_t, num_actions)
        if hasattr(rule_episodic, "memory_policy_bias"):
          bias = rule_episodic.memory_policy_bias(rp, memory, out_t)
          out_t = dict(out_t) | {"logits": out_t["logits"] + bias}
        act = jax.random.categorical(k, out_t["logits"], axis=-1).astype(jnp.int32)
        es2, obs2, r, term = env_step(k, es_t, act)
        nh = jnp.where(term[:, None], jnp.zeros_like(nh), nh)
        return (es2, obs2, nh), (out_t, act, r, term)
      (es2, obs2, h2), traj = jax.lax.scan(rollout_step, (es, obs, h), jax.random.split(rng, horizon))
      outs, acts, r, term = traj
      sg = jax.tree.map(jax.lax.stop_gradient, outs)
      meta_out, new_memory = rule_episodic.apply_rule(rp, memory, sg, acts, r, term)
      loss, _ = rule_episodic.agent_loss(outs, acts, r, meta_out, pi_cost=1.0, y_cost=0.0, z_cost=0.0, backprop=True)
      return loss, (es2, obs2, h2, new_memory)
    (loss, (es2, obs2, h2, new_memory)), g = jax.value_and_grad(loss_fn, has_aux=True)(p)
    g = compact_agent.freeze_key_grads(g)
    eff_lr = lr * (rule_episodic.inner_lr_multiplier(rp) if hasattr(rule_episodic, "inner_lr_multiplier") else 1.0)
    p, opt = Adam.update(p, g, opt, lr=eff_lr)
    return (p, opt, es2, obs2, h2, new_memory), (p, loss)

  scan_eval = jax.jit(lambda carry, rngs: jax.lax.scan(train_step, carry, rngs))
  rngs = jax.random.split(jax.random.PRNGKey(42000 + seed), inner_steps)
  carry = (agent, Adam.init(agent), es, obs, h, mem)
  carry, (ps, losses) = scan_eval(carry, rngs)
  rows = []
  for i in range(0, inner_steps, 10):
    rows.append((i, regret_of(jax.tree.map(lambda x: x[i], ps), env, vtab, num_actions, hidden), float(losses[i])))
  rows.append((inner_steps - 1, regret_of(jax.tree.map(lambda x: x[-1], ps), env, vtab, num_actions, hidden), float(losses[-1])))
  return rows


if __name__ == "__main__":
  seed = int(sys.argv[1]) if len(sys.argv) > 1 else 50001
  art_path = sys.argv[2] if len(sys.argv) > 2 else "artifacts/nanodisco_rule_v1.pkl"
  d = pickle.load(open(art_path, "rb"))
  rp, agent = d["rule"], d["agents"]["default"]
  env = make_env("det", seed)
  qtab, vtab = mdps.q_tables(env, gamma=0.99)
  mem = rule_episodic.initial_memory(memory=12, batch_size=env["batch_size"], key_dim=64,
                                     value_dim=64, slots=d.get("memconfig", {}).get("slots", 512))
  t0 = time.time()
  print("oracle-BC ceiling run...", flush=True)
  bc = oracle_bc_run(agent, env, qtab, vtab)
  print("step regret loss")
  for r in bc:
    print(f"BC   {r[0]:4d} {r[1]:.2f} {r[2]:.3f}")
  print("shipped rule tracked run...", flush=True)
  tr = rule_run_tracked(rp, mem, agent, env, qtab, vtab)
  for r in tr:
    print(f"RULE {r[0]:4d} {r[1]:.2f} {r[2]:.3f}")
  print(f"total {time.time() - t0:.0f}s")
