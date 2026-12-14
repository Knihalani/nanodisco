"""End-to-end BPTT meta-training of the continuous rule directly on Brax physics.

Dense-reward physics gives strong meta-gradient signal, sidestepping the sparse
credit problems of procedural tasks.  The objective is post-inner-training
deterministic rollout reward -- meta-learning shapes the rule so that inner
learning on real robotics produces capable behavior fast.

Usage: python bench/cont_bptt_brax.py ENVNAME [inner_steps] [batch] [iters]
"""
from __future__ import annotations

import os
import sys
import time
import pickle

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import contenvs, agent_cont, rule_cont, cont_train
from nanodisco.core import Adam
from nanodisco.compilecache import enable as enable_compile_cache

HIDDEN, LATENT, KEY_DIM, VALUE_DIM, SLOTS, MEMVEC, NUM_PROBES, HORIZON = 96, 8, 32, 64, 128, 12, 64, 20


def inner_train_scan(rparams, aparams, opt, memory, env, env_state, obs, astate, rngs, inner_lr):
  act_dim = env["act_dim"]
  scan_inputs = (rngs, jnp.arange(rngs.shape[0]))

  def step(carry, scan_input):
    step_rngs, step_index = scan_input
    p, opt_state, env_state, obs, h, memory = carry

    def rollout_step(scan_carry, step_rng):
      env_state_t, obs_t, h_t = scan_carry
      out_t, new_h = agent_cont.forward(p, h_t, obs_t, act_dim)
      act_rng, env_rng = jax.random.split(step_rng)
      action = agent_cont.sample_action(p, out_t, act_rng)
      new_env_state, next_obs, reward, terminal = env["step"](env_rng, env_state_t, action)
      new_h = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
      return (new_env_state, next_obs, new_h), (obs_t, out_t, action, reward, terminal)

    (new_env_state, final_obs, final_h), traj = jax.lax.scan(
        rollout_step, (env_state, obs, h), step_rngs)
    observations, outs, actions, rewards, terminal = traj
    outs = dict(outs)
    outs["obs"] = observations
    taken_keys = jax.vmap(jax.vmap(agent_cont.encode_taken_key, in_axes=(None, 0, 0, 0)), in_axes=(None, 0, 0, 0))(
        p, outs["state_key"], outs["base_key"], actions)
    outs_sg = jax.tree.map(jax.lax.stop_gradient, outs)
    meta_out, new_memory = rule_cont.apply_rule(
        rparams, memory, outs_sg, actions, rewards, terminal, taken_keys=taken_keys)
    tau = jnp.exp(jnp.clip(rparams.get("kernel_tau", jnp.asarray(0.0, dtype=jnp.float32)), -4.0, 4.0)) + 1e-3
    weights = rule_cont.kernel_weights(actions, outs_sg["probes"], tau)

    def batch_loss(p_inner):
      def replay_step(h_t, inp):
        obs_t, terminal_t = inp
        out_t, new_h = agent_cont.forward(p_inner, h_t, obs_t, act_dim)
        new_h = jnp.where(terminal_t[:, None], jnp.zeros_like(new_h), new_h)
        return new_h, out_t
      _, replay_outs = jax.lax.scan(replay_step, h, (observations, terminal))
      loss, _ = rule_cont.agent_loss(
          replay_outs, actions, rewards, meta_out,
          pi_cost=1.0, y_cost=0.0, z_cost=0.0, backprop=False, weights=weights)
      return loss

    def epoch_step(carry_epoch, _):
      p_e, opt_e = carry_epoch
      loss, grads = jax.value_and_grad(batch_loss)(p_e)
      eff_lr = inner_lr * rule_cont.inner_lr_multiplier(rparams)
      grads = cont_train.freeze_key_grads(grads) if hasattr(cont_train, "freeze_key_grads") else grads
      p_e, opt_e = Adam.update(p_e, grads, opt_e, lr=eff_lr)
      return (p_e, opt_e), loss

    (p, opt_state), losses = jax.lax.scan(epoch_step, (p, opt_state), jnp.arange(2))
    return (p, opt_state, new_env_state, final_obs, final_h, new_memory), None

  import os as _os
  grad_steps = int(_os.environ.get("GRAD_STEPS", "4"))
  n_all = scan_inputs[0].shape[0]
  n_pre = max(0, n_all - grad_steps)
  init = (aparams, opt, env_state, obs, astate, memory)
  if n_pre > 0:
    pre_inputs = (scan_inputs[0][:n_pre], scan_inputs[1][:n_pre])
    pre_carry, _ = jax.lax.scan(step, init, pre_inputs)
    init = jax.tree.map(jax.lax.stop_gradient, pre_carry)
  post_inputs = (scan_inputs[0][n_pre:], scan_inputs[1][n_pre:])
  step = jax.checkpoint(step)
  final_carry, _ = jax.lax.scan(step, init, post_inputs)
  return final_carry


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
    # pre-inner deterministic eval: baseline for improvement objective
    def vstep_pre(carry, step_rng):
      es, o, hh = carry
      out_t, new_h = agent_cont.forward(aparams, hh, o, act_d)
      nes, nobs, rew, term = env["step"](step_rng, es, out_t["mu"])
      return (nes, nobs, new_h), rew
    vr = jax.random.split(jax.random.PRNGKey(123), HORIZON)
    _, pre_rews = jax.lax.scan(vstep_pre, (env_state, obs, astate), vr)

    (p, opt_state, env_state2, obs2, h, memory) = inner_train_scan(
        rparams, aparams, opt, memory, env, env_state, obs, astate, rngs, inner_lr)

    def vstep(carry, step_rng):
      es, o, hh = carry
      out_t, new_h = agent_cont.forward(p, hh, o, act_d)
      act_rng, env_rng = jax.random.split(step_rng)
      nes, nobs, rew, term = env["step"](env_rng, es, out_t["mu"])
      return (nes, nobs, new_h), rew
    _, rews = jax.lax.scan(vstep, (env_state2, obs2, astate), vr)
    import os as _os
    if _os.environ.get("IMPROVEMENT_OBJ", "1") == "1":
      return -(jnp.mean(rews) - jax.lax.stop_gradient(jnp.mean(pre_rews)))
    return -jnp.mean(rews)

  return objective


def main():
  enable_compile_cache()
  envname = sys.argv[1] if len(sys.argv) > 1 else "halfcheetah"
  inner_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 24
  batch = int(sys.argv[3]) if len(sys.argv) > 3 else 48
  iters = int(sys.argv[4]) if len(sys.argv) > 4 else 300
  meta_lr = 1e-3

  if envname.startswith("cspin") or envname.startswith("cbandit") or envname.startswith("ctrack") or envname.startswith("cmemory"):
    from nanodisco import contmdps
    env = contmdps.make_env(envname, batch, horizon=HORIZON, seed=0)
  else:
    env = contenvs.make_env(envname, batch, horizon=HORIZON)
  art = pickle.load(open("artifacts/contsup_final.pkl", "rb"))
  base_rule = dict(art["rule"])
  base_rule.setdefault("kernel_tau", jnp.asarray(-1.2, dtype=jnp.float32))
  base_rule.setdefault("ground_gain", jnp.asarray(8.0, dtype=jnp.float32))
  for fk in ("_contrast_dir", "_dirscale"):
    if fk in base_rule:
      base_rule[fk] = jnp.asarray(base_rule[fk], dtype=jnp.float32)

  nseed = int(os.environ.get("NSEED", "4"))
  obj_single = make_meta_objective(env, batch, inner_steps, 1e-3)

  def obj_multi(rparams, seeds):
    losses, grads = jax.vmap(jax.value_and_grad(obj_single), in_axes=(None, 0))(rparams, seeds)
    return jnp.mean(losses), jax.tree.map(lambda x: jnp.mean(x, axis=0), grads)

  obj = jax.jit(obj_multi)
  # CRN: fixed seed set -- identical rollout noise every iteration, so meta-updates
  # see consistent comparisons instead of noise.  Rotate the set slowly to limit
  # seed-overfitting.
  master = jax.random.PRNGKey(int(os.environ.get("CRN_MASTER", "20480")))
  seeds = jax.random.split(master, nseed)
  opt = Adam.init(base_rule)
  rparams = base_rule
  best = (1e9, None)
  for it in range(iters):
    t0 = time.time()
    if it % 100 == 99:
      master, sub = jax.random.split(master)
      seeds = jax.random.split(sub, nseed)
    loss, g = obj(rparams, seeds)
    g = jax.tree.map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0) if isinstance(x, jnp.ndarray) else x, g)
    gnorm = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(g) if isinstance(x, jnp.ndarray)))
    scale = jnp.minimum(1.0, 5.0 / (gnorm + 1e-9))
    g = jax.tree.map(lambda x: x * scale, g)
    rparams, opt = Adam.update(rparams, g, opt, lr=meta_lr)
    if it % 10 == 0 or it == iters - 1:
      print(f"iter {it}: neg-reward {float(loss):.4f} ({time.time()-t0:.0f}s)", flush=True)
      pickle.dump({"rule": rparams}, open(f"artifacts/contbrax_{envname}_ckpt.pkl", "wb"))
      if float(loss) < best[0]:
        best = (float(loss), jax.tree.map(lambda x: np.asarray(x), rparams))
        pickle.dump({"rule": rparams, "loss": float(loss)}, open(f"artifacts/contbrax_{envname}_best.pkl", "wb"))
  pickle.dump({"rule": rparams}, open(f"artifacts/contbrax_{envname}_final.pkl", "wb"))
  print("done")


if __name__ == "__main__":
  main()
