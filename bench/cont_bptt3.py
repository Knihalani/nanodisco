"""CRN multi-stream BPTT meta-training for the continuous rule.

Diagnosis of the original noise-walk: cont_bptt.py resamples the environment
noise streams EVERY iteration (PRNGKey(it*7+1)), so the objective is a different
random function each step and the 'gradient' is mostly noise.  Fix (common
random numbers, the same trick that fixed black-box selection):

  - FIXED noise streams across all iterations: the meta-objective becomes a
    fixed deterministic function; gradients are consistent and descend it.
  - MULTIPLE streams per scenario (K): the objective is the mean over streams,
    so the gradient is not tuned to one lucky/unlucky stream; K streams of
    variance-averaging.
  - HELD-OUT streams evaluated periodically: detects overfitting-to-streams.
  - Inner loop matches deployment: DEPOCHS epochs per window (proven ingredient).
"""
from __future__ import annotations

import sys
import time
import pickle

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import contmdps, agent_cont, rule_cont, cont_train
from nanodisco.core import Adam
from nanodisco.compilecache import enable as enable_compile_cache

HIDDEN, LATENT, KEY_DIM, VALUE_DIM, SLOTS, MEMVEC, NUM_PROBES, HORIZON = 96, 8, 32, 64, 128, 12, 16, 20


def inner_train_scan(rparams, aparams, opt, memory, env, env_state, obs, astate, rngs, inner_lr, epochs):
  act_d = env["act_dim"]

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
          pi_cost=1.0, y_cost=0.0, z_cost=0.0, backprop=True, weights=weights)
      return loss

    eff_lr = inner_lr * rule_cont.inner_lr_multiplier(rparams)
    for _e in range(epochs):
      loss, grads = jax.value_and_grad(batch_loss)(p)
      grads = cont_train.freeze_key_grads(grads)
      p, opt_state = Adam.update(p, grads, opt_state, lr=eff_lr)
    sg_memory = jax.tree.map(lambda x: jax.lax.stop_gradient(x) if isinstance(x, jnp.ndarray) else x, new_memory)
    return (p, opt_state, new_env_state, final_obs, final_h, sg_memory), None

  return jax.lax.scan(jax.checkpoint(step), (aparams, opt, env_state, obs, astate, memory), rngs)[0]


def make_meta_objective(env, batch, inner_steps, inner_lr, epochs):
  act_d = env["act_dim"]
  obs_dim = env["obs_dim"]

  def objective(rparams, stream_key):
    """stream_key: FIXED per-stream key; same key every iteration (CRN)."""
    rng, k1, kr = jax.random.split(stream_key, 3)
    aparams = agent_cont.init_params(k1, obs_dim, act_d, num_probes=NUM_PROBES,
                                     hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
    memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
    opt = Adam.init(aparams)
    env_state, obs = env["reset"](kr)
    astate = agent_cont.initial_state(batch, HIDDEN)
    rngs = jax.random.split(rng, inner_steps)
    rngs = jax.vmap(lambda r: jax.random.split(r, HORIZON))(rngs)
    (p, opt_state, env_state, obs, h, memory) = inner_train_scan(
        rparams, aparams, opt, memory, env, env_state, obs, astate, rngs, inner_lr, epochs)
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


def main():
  enable_compile_cache()
  inner_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 16
  batch = int(sys.argv[2]) if len(sys.argv) > 2 else 32
  iters = int(sys.argv[3]) if len(sys.argv) > 3 else 300
  K = int(sys.argv[4]) if len(sys.argv) > 4 else 4
  epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 4
  meta_lr = float(sys.argv[6]) if len(sys.argv) > 6 else 1e-3

  kinds = [("cbanditd", 0), ("cbanditd", 3)]
  envs = [(k, contmdps.make_env(k, batch, horizon=HORIZON, act_dim=4, seed=s)) for k, s in kinds]

  art = pickle.load(open("artifacts/contbptt_final.pkl", "rb"))
  base_rule = dict(art.get("rule", art))
  base_rule["kernel_tau"] = jnp.asarray(base_rule.get("kernel_tau", jnp.asarray(-1.2, dtype=jnp.float32)), dtype=jnp.float32)

  # FIXED stream keys per scenario (CRN): same streams every iteration
  train_keys = {k: jax.random.split(jax.random.PRNGKey(1000 + i), K) for i, (k, _) in enumerate(kinds)}
  holdout_keys = {k: jax.random.split(jax.random.PRNGKey(5000 + i), 2) for i, (k, _) in enumerate(kinds)}

  objectives = {}
  for k, e in envs:
    obj = make_meta_objective(e, batch, inner_steps, 1e-3, epochs)
    vg = jax.jit(jax.value_and_grad(obj))
    # sequential stream loop: flat memory footprint, linear time
    def make_streamed(vg):
      def streamed(rparams, keys):
        loss0, g0 = vg(rparams, keys[0])
        n = 1.0
        for ki in range(1, keys.shape[0]):
          li, gi = vg(rparams, keys[ki])
          loss0 = loss0 + li
          g0 = jax.tree.map(lambda a, b: a + b, g0, gi)
          n += 1.0
        return loss0 / n, jax.tree.map(lambda x: x / n, g0)
      return streamed
    objectives[k] = make_streamed(vg)
    print(f"objective ready: {k}", flush=True)

  opt = Adam.init(base_rule)
  rparams = base_rule
  hist = []
  best_holdout = 1e9
  for it in range(iters):
    t0 = time.time()
    tot_loss, tot_grads = 0.0, None
    for k, _ in kinds:
      loss, g = objectives[k](rparams, train_keys[k])
      tot_loss += float(loss) / len(kinds)
      tot_grads = g if tot_grads is None else jax.tree.map(lambda a, b: a + b, tot_grads, g)
    tot_grads = jax.tree.map(lambda x: x / len(kinds), tot_grads)
    tot_grads = jax.tree.map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0) if isinstance(x, jnp.ndarray) else x, tot_grads)
    gnorm = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(tot_grads) if isinstance(x, jnp.ndarray)))
    scale = jnp.minimum(1.0, 5.0 / (gnorm + 1e-9))
    tot_grads = jax.tree.map(lambda x: x * scale, tot_grads)
    rparams, opt = Adam.update(rparams, tot_grads, opt, lr=meta_lr)
    hist.append(tot_loss)
    if it % 10 == 0 or it == iters - 1:
      # held-out streams: same objective family, fresh noise
      ho = 0.0
      for k, _ in kinds:
        obj = objectives[k]
        loss, _ = obj(rparams, holdout_keys[k])
        ho += float(loss) / len(kinds)
      marker = ""
      if ho < best_holdout:
        best_holdout = ho
        pickle.dump({"rule": rparams, "hist": hist, "holdout": ho}, open("artifacts/contbptt3_best.pkl", "wb"))
        marker = " *best*"
      print(f"iter {it}: train {tot_loss:.4f} holdout {ho:.4f} ({time.time()-t0:.0f}s){marker}", flush=True)
      pickle.dump({"rule": rparams, "hist": hist}, open("artifacts/contbptt3_ckpt.pkl", "wb"))
  pickle.dump({"rule": rparams, "hist": hist}, open("artifacts/contbptt3_final.pkl", "wb"))
  print("done", flush=True)


if __name__ == "__main__":
  main()
