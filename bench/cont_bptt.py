"""Differentiable meta-bootstrap for the continuous rule.

Continuous actions are reparameterization-differentiable and the procedural
envs are smooth, so (unlike the discrete system) meta-gradients through the
inner training loop are well-defined end-to-end.  Objective: exact regret of
the deterministic policy after K inner updates, backpropagated through the
whole unrolled scan.  This is a BOOTSTRAP mechanism (grounding the rule in
continuous statistics), not a collapse detector -- long-horizon stability stays
with black-box refinement afterward, mirroring the proven hybrid.
"""

from __future__ import annotations

import sys
import time
import pickle

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import contmdps, agent_cont, rule_cont, cont_train
from nanodisco.core import Adam
from nanodisco.compilecache import enable as enable_compile_cache

HIDDEN = 96
LATENT = 8
KEY_DIM = 32
VALUE_DIM = 64
SLOTS = 128
MEMVEC = 12
NUM_PROBES = 16
HORIZON = 20


def inner_train_scan(rparams, aparams, opt, memory, env, env_state, obs, astate, rngs, inner_lr):
  """Fully differentiable unrolled inner training; returns final agent params and memory."""
  act_d = env["act_dim"]
  batch = obs.shape[0]

  def step(carry, step_rngs):
    p, opt_state, env_state, obs, h, memory = carry

    def rollout_step(scan_carry, step_rng):
      env_state_t, obs_t, h_t = scan_carry
      out_t, new_h = agent_cont.forward(p, h_t, obs_t, act_d)
      act_rng, env_rng = jax.random.split(step_rng)
      action = agent_cont.sample_action(p, out_t, act_rng)
      new_env_state, next_obs, reward, terminal = env["step"](env_rng, env_state_t, action)
      new_h = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
      return (new_env_state, next_obs, new_h), (obs_t, out_t, action, reward, terminal)

    (new_env_state, final_obs, final_h), traj = jax.lax.scan(
        rollout_step, (env_state, obs, h), step_rngs)
    observations, outs, actions, rewards, terminal = traj
    taken_keys = jax.vmap(jax.vmap(agent_cont.encode_taken_key, in_axes=(None, 0, 0, 0)), in_axes=(None, 0, 0, 0))(
        p, outs["state_key"], outs["base_key"], actions)
    meta_out, new_memory = rule_cont.apply_rule(
        rparams, memory, outs, actions, rewards, terminal, taken_keys=taken_keys)
    tau = jnp.exp(jnp.clip(rparams.get("kernel_tau", jnp.asarray(0.0, dtype=jnp.float32)), -4.0, 4.0)) + 1e-3
    weights = rule_cont.kernel_weights(actions, outs["probes"], tau)

    def batch_loss(p_inner):
      def replay_step(h_t, inp):
        obs_t, terminal_t = inp
        out_t, new_h = agent_cont.forward(p_inner, h_t, obs_t, act_d)
        new_h = jnp.where(terminal_t[:, None], jnp.zeros_like(new_h), new_h)
        return new_h, out_t
      _, replay_outs = jax.lax.scan(replay_step, h, (observations, terminal))
      loss, _ = rule_cont.agent_loss(
          replay_outs, actions, rewards, meta_out,
          pi_cost=1.0, y_cost=0.0, z_cost=0.0, backprop=False, weights=weights)
      return loss

    loss, grads = jax.value_and_grad(batch_loss)(p)
    eff_lr = inner_lr * rule_cont.inner_lr_multiplier(rparams)
    grads = cont_train.freeze_key_grads(grads)
    p, opt_state = Adam.update(p, grads, opt_state, lr=eff_lr)
    return (p, opt_state, new_env_state, final_obs, final_h, new_memory), None

  return jax.lax.scan(step, (aparams, opt, env_state, obs, astate, memory), rngs)[0]


def make_meta_objective(env, batch, inner_steps, inner_lr):
  act_d = env["act_dim"]
  obs_dim = env["obs_dim"]

  def objective(rparams, rng):
    rng, k1, kr = jax.random.split(rng, 3)
    aparams = agent_cont.init_params(k1, obs_dim, act_d, num_probes=NUM_PROBES,
                                     hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
    memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
    opt = Adam.init(aparams)
    env_state, obs = env["reset"](kr)
    astate = agent_cont.initial_state(batch, HIDDEN)
    rngs = jax.random.split(rng, inner_steps)
    rngs = jax.vmap(lambda r: jax.random.split(r, HORIZON))(rngs)
    (p, opt_state, env_state, obs, h, memory) = inner_train_scan(
        rparams, aparams, opt, memory, env, env_state, obs, astate, rngs, inner_lr)
    # deterministic validation rollout reward -> exact regret
    def vstep(carry, step_rng):
      es, o, hh = carry
      out_t, new_h = agent_cont.forward(p, hh, o, act_d)
      act_rng, env_rng = jax.random.split(step_rng)
      nes, nobs, rew, term = env["step"](env_rng, es, out_t["mu"])
      return (nes, nobs, new_h), rew
    vr = jax.random.split(jax.random.PRNGKey(123), HORIZON)
    _, rews = jax.lax.scan(vstep, (env_state, obs, astate), vr)
    return jnp.mean(env["opt_reward"] - rews)

  return objective


def make_meta_objective_velocity(env, batch, inner_steps, inner_lr):
  """Velocity-objective variant for physics envs: maximize mean forward
  velocity (qd[:, 0]) of the deterministic validation policy, instead of env
  reward.  Rationale: humanoid/cheetah-class rewards mix alive bonuses and
  control costs that reward standing still -- meta-training on raw env reward
  amplifies the standing trap, while forward velocity is exactly the demo
  metric and is impossible to harvest without actual locomotion."""
  act_d = env["act_dim"]
  obs_dim = env["obs_dim"]

  def objective(rparams, rng):
    rng, k1, kr = jax.random.split(rng, 3)
    aparams = agent_cont.init_params(k1, obs_dim, act_d, num_probes=NUM_PROBES,
                                     hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
    memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
    opt = Adam.init(aparams)
    env_state, obs = env["reset"](kr)
    astate = agent_cont.initial_state(batch, HIDDEN)
    rngs = jax.random.split(rng, inner_steps)
    rngs = jax.vmap(lambda r: jax.random.split(r, HORIZON))(rngs)
    (p, opt_state, env_state, obs, h, memory) = inner_train_scan(
        rparams, aparams, opt, memory, env, env_state, obs, astate, rngs, inner_lr)
    def vstep(carry, step_rng):
      es, o, hh = carry
      out_t, new_h = agent_cont.forward(p, hh, o, act_d)
      act_rng, env_rng = jax.random.split(step_rng)
      nes, nobs, rew, term = env["step"](env_rng, es, out_t["mu"])
      vel = nes.pipeline_state.qd[:, 0] if hasattr(nes, "pipeline_state") else jnp.zeros((obs.shape[0],))
      return (nes, nobs, new_h), jnp.mean(vel)
    vr = jax.random.split(jax.random.PRNGKey(123), HORIZON)
    _, vels = jax.lax.scan(vstep, (env_state, obs, astate), vr)
    return -jnp.mean(vels)

  return objective


def main():
  enable_compile_cache()
  inner_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 16
  batch = int(sys.argv[2]) if len(sys.argv) > 2 else 32
  iters = int(sys.argv[3]) if len(sys.argv) > 3 else 300
  meta_lr = 3e-3

  kinds = [("cbanditd", 0), ("ctrack", 0), ("cmemory", 0)]
  envs = [(k, contmdps.make_env(k, batch, horizon=HORIZON, act_dim=4, seed=s)) for k, s in kinds]

  art = pickle.load(open("artifacts/contsup_final.pkl", "rb"))
  base_rule = dict(art.get("rule", art))
  base_rule["kernel_tau"] = jnp.asarray(-1.2, dtype=jnp.float32)
  base_rule["ground_gain"] = jnp.asarray(8.0, dtype=jnp.float32)
  for _fk in ("_contrast_dir", "_dirscale"):
    if _fk in base_rule:
      base_rule[_fk] = jnp.asarray(base_rule[_fk], dtype=jnp.float32)
  _kr = jax.random.PRNGKey(42)
  base_rule["key_in"] = {"w": jax.random.normal(_kr, base_rule["key_in"]["w"].shape) * 0.3,
                         "b": jnp.zeros_like(base_rule["key_in"]["b"])}

  objectives = [(k, jax.jit(jax.value_and_grad(make_meta_objective(e, batch, inner_steps, 1e-3)))) for k, e in envs]
  opt = Adam.init(base_rule)
  rparams = base_rule
  hist = []
  for it in range(iters):
    t0 = time.time()
    rng = jax.random.PRNGKey(it * 7 + 1)
    tot_loss = 0.0
    tot_grads = None
    for k, obj in objectives:
      loss, g = obj(rparams, rng)
      tot_loss += float(loss) / len(objectives)
      tot_grads = g if tot_grads is None else jax.tree.map(lambda a, b: a + b, tot_grads, g)
    tot_grads = jax.tree.map(lambda x: x / len(objectives), tot_grads)
    # sanitize sparse NaN/inf backward noise from the memory chain, then clip
    tot_grads = jax.tree.map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0) if isinstance(x, jnp.ndarray) else x, tot_grads)
    gnorm = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(tot_grads) if isinstance(x, jnp.ndarray)))
    scale = jnp.minimum(1.0, 5.0 / (gnorm + 1e-9))
    tot_grads = jax.tree.map(lambda x: x * scale, tot_grads)
    rparams, opt = Adam.update(rparams, tot_grads, opt, lr=meta_lr)
    hist.append(tot_loss)
    if it % 10 == 0 or it == iters - 1:
      print(f"iter {it}: FIXED mean regret {tot_loss:.4f} ({time.time()-t0:.0f}s)", flush=True)
      pickle.dump({"rule": rparams, "hist": hist}, open("artifacts/contbptt_ckpt.pkl", "wb"))
  pickle.dump({"rule": rparams, "hist": hist}, open("artifacts/contbptt_final.pkl", "wb"))
  print("done", hist[-5:])


if __name__ == "__main__":
  main()
