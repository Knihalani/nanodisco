"""Test multi-step inner regression per rollout (deployment compute knob).

In the deployment-faithful config the rule targets are causal functions of the
rollout data.  Once the trajectory is collected, the agent can take several Adam
micro-steps regressing onto the same targets over the recorded observations —
same number of environment interactions, more compute.  Measures whether
target-tracking lag is part of the residual regret gap.
"""
from __future__ import annotations

import sys
import pickle
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import mdps, agent as compact_agent, rule_episodic
from nanodisco.core import Adam
from nanodisco.mdp_validate import modal_returns
from nanodisco.discovery.evaluate import make_env


from nanodisco.core import categorical_kl


def run_epochs(rp, agent, env, qtab, vtab, epochs=1, inner_steps=150, lr=1e-2, seed=0):
  num_actions = env["num_actions"]
  hidden = int(agent["gru_h"]["w"].shape[0])
  batch = env["batch_size"]
  horizon = env["horizon"]

  def env_step(rng, state, action):
    return mdps.step(rng, state, action, env)

  es, obs, _, _ = mdps.reset(jax.random.PRNGKey(43000 + seed), env)
  h = compact_agent.initial_state(batch, hidden)
  mem0 = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64, value_dim=64, slots=512)

  lr_eff = lr * float(rule_episodic.inner_lr_multiplier(rp))

  def train_step(carry, rng):
    p, opt, es, obs, h, memory = carry

    def rollout_step(c, k):
      es_t, obs_t, h_t = c
      out_t, nh = compact_agent.forward(p, h_t, obs_t, num_actions)
      act = jax.random.categorical(k, out_t["logits"], axis=-1).astype(jnp.int32)
      es2, obs2, r, term = env_step(k, es_t, act)
      nh = jnp.where(term[:, None], jnp.zeros_like(nh), nh)
      return (es2, obs2, nh), (out_t, act, r, term, obs_t)
    (es2, obs2, h2), traj = jax.lax.scan(rollout_step, (es, obs, h), jax.random.split(rng, horizon))
    outs, acts, r, term, obs_seq = traj
    meta_out, new_memory = rule_episodic.apply_rule(rp, memory, outs, acts, r, term)
    pi_target = jax.lax.stop_gradient(meta_out["pi"])
    term_mask = 1.0 - term.astype(jnp.float32)

    def loss_fn(pp):
      def step_fn(hh, ob):
        out, nhh = compact_agent.forward(pp, hh, ob, num_actions)
        return nhh, out
      _, outs2 = jax.lax.scan(step_fn, h, obs_seq)
      kl = categorical_kl(pi_target, outs2["logits"])
      return jnp.mean(kl * term_mask)

    def micro(po, _):
      pcur, ocur = po
      lv, g = jax.value_and_grad(loss_fn)(pcur)
      g = compact_agent.freeze_key_grads(g)
      pcur, ocur = Adam.update(pcur, g, ocur, lr=lr_eff)
      return (pcur, ocur), lv

    (p, opt), micro_losses = jax.lax.scan(micro, (p, opt), jnp.arange(epochs))
    return (p, opt, es2, obs2, h2, new_memory), (p, micro_losses[0])

  scan_eval = jax.jit(lambda carry, rngs: jax.lax.scan(train_step, carry, rngs))
  rngs = jax.random.split(jax.random.PRNGKey(42000 + seed), inner_steps)
  carry = (agent, Adam.init(agent), es, obs, h, mem0)
  carry, (ps, losses) = scan_eval(carry, rngs)
  rows = []
  for i in range(0, inner_steps, 10):
    p_i = jax.tree.map(lambda x: x[i], ps)
    mr = modal_returns(p_i, env, num_actions, hidden)
    rows.append((i, float(jnp.mean(jnp.array(vtab)[:, 0, :] - mr)), float(losses[i])))
  p_f = jax.tree.map(lambda x: x[-1], ps)
  mr = modal_returns(p_f, env, num_actions, hidden)
  rows.append((inner_steps - 1, float(jnp.mean(jnp.array(vtab)[:, 0, :] - mr)), float(losses[-1])))
  return rows


if __name__ == "__main__":
  seed = int(sys.argv[1]) if len(sys.argv) > 1 else 50001
  d = pickle.load(open("artifacts/nanodisco_rule_v1.pkl", "rb"))
  rp, agent = d["rule"], d["agents"]["default"]
  for kind in ("det", "stoch"):
    env = make_env(kind, seed)
    qtab, vtab = mdps.q_tables(env, gamma=0.99)
    for ep in (1, 2, 4):
      rows = run_epochs(rp, agent, env, qtab, vtab, epochs=ep)
      traj = " ".join(f"{r[1]:.1f}" for r in rows)
      print(f"{kind} epochs={ep}: regret@{rows[-1][0]}={rows[-1]:.2f}" if False else
            f"{kind} epochs={ep}: final {rows[-1][1]:.2f} | curve {traj}", flush=True)
