"""Continuous-action inner training loop (deployment-matched).

Mirrors scan_online_inner_updates_adam_epochs_curve: environment rollout outside
the gradient computation, rule converts the rollout into probe-space targets,
agent distills them with cached-rollout epochs.  Actions are continuous Gaussian
samples; taken-action keys are encoded with the agent's act_enc so memory writes
land in the same continuous-action key space the probes query.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import agent_cont
from .core import Adam, dense


FROZEN = ("key_obs", "act_enc", "time_code", "probe_delta", "base_probes", "probe_scale")


def freeze_key_grads(grads):
  out = dict(grads)
  for name in FROZEN:
    if name in out:
      out[name] = jax.tree.map(jnp.zeros_like, out[name])
  return out


def scan_online_inner_updates_cont(agent_params, opt_state, rule_params, rule_memory,
                                   env_step_impl, env_state, obs, agent_state, rngs,
                                   act_dim: int, hidden: int, inner_lr: float,
                                   validation_fn, epochs: int = 1,
                                   pi_cost: float = 1.0, y_cost: float = 1.0, z_cost: float = 1.0,
                                   validation_stride: int = 1):
  from . import rule_cont as rule_impl
  # Flat-buffer Adam: the live (non-frozen) leaves' m/v are carried as one flat
  # vector, and each update is one elementwise pass over concatenated grads/params
  # (same per-element ops as Adam.update; measured rounding-level, <=1.2e-7). Frozen leaves keep
  # m = v = 0 and p unchanged, exactly as Adam.update(frozen=...) leaves them.
  frozen_all = FROZEN + ("key_version",)
  live = [k for k in agent_params if k not in frozen_all]
  live_tree = {k: agent_params[k] for k in live}
  live_leaves, live_def = jax.tree.flatten(live_tree)
  sizes = [x.size for x in live_leaves]
  offs = [sum(sizes[:i]) for i in range(len(sizes) + 1)]

  def flat(tree):
    return jnp.concatenate([jnp.ravel(x) for x in jax.tree.leaves({k: tree[k] for k in live})])

  def unflat(vec):
    return jax.tree.unflatten(live_def, [vec[offs[i]:offs[i + 1]].reshape(x.shape)
                                         for i, x in enumerate(live_leaves)])

  def adam_flat(p_e, grads, opt_e, lr, beta1=0.9, beta2=0.999, eps=1e-8, max_norm=1.0):
    g = jnp.nan_to_num(flat(grads), nan=0.0, posinf=0.0, neginf=0.0)
    t = opt_e["t"] + 1
    m = beta1 * opt_e["m"] + (1.0 - beta1) * g
    v = beta2 * opt_e["v"] + (1.0 - beta2) * jnp.square(g)
    bc1 = 1.0 - beta1 ** t
    bc2 = 1.0 - beta2 ** t
    step = lr * (m / bc1) / (jnp.sqrt(jax.lax.stop_gradient(v) / bc2) + eps)
    new_p = flat(p_e) - jnp.clip(step, -max_norm, max_norm)
    return dict(p_e) | unflat(new_p), {"m": m, "v": v, "t": t}

  if isinstance(opt_state["m"], dict):
    opt_flat = {"m": flat(opt_state["m"]), "v": flat(opt_state["v"]), "t": opt_state["t"]}
  else:
    opt_flat = opt_state  # already flat: chunked deployment continuation
  init = (agent_params, opt_flat, env_state, obs, agent_state, rule_memory)

  def step(carry, scan_input):
    step_rngs, step_index = scan_input
    p, opt_state, env_state, obs, h, memory = carry

    # Rollout computes only what action sampling needs (torso, GRU, Gaussian
    # head); probes/logits/z/keys are evaluated afterwards as one batched (T*B)
    # call from the stored observations and hidden states (same values).
    # All per-step action noise is drawn in one batched call before the scan
    # (same keys, same bits as split + normal inside the loop).
    act_rngs, env_rngs = jnp.moveaxis(jax.vmap(jax.random.split)(step_rngs), 1, 0)
    eps_all = jax.vmap(lambda k: jax.random.normal(k, (obs.shape[0], act_dim), dtype=jnp.float32))(act_rngs)
    # optional temporally-correlated exploration noise (AR(1) across the horizon):
    # iid per-step noise cancels torque coordination within a few steps, destroying
    # the sustained joint-extension patterns locomotion gaits are made of; theta
    # controls persistence (0 = iid, 0.8-0.9 = strongly correlated).  the AR(1)
    # stationary variance is preserved by scaling the innovation noise.
    import os as _oseps
    _theta = float(_oseps.environ.get("EXPLORE_THETA", "0"))
    if _theta > 0.0:
      _innov = jnp.sqrt(1.0 - _theta ** 2)
      def _ar1(c, x):
        nc = _theta * c + _innov * x
        return nc, nc
      _, eps_all = jax.lax.scan(_ar1, jnp.zeros_like(eps_all[0]), eps_all)
      eps_all = eps_all + jax.random.normal(act_rngs[0], (1,) + tuple(eps_all.shape[1:]), dtype=jnp.float32) * 0.0

    fuse_x = "heads_x" in p
    if fuse_x:
      # Per rollout step x feeds two GEMMs (gru_x, and heads_x of which sampling
      # needs only the mu/log_std columns): one (B,F)x(F,3H+2A) GEMM, weights
      # concatenated once outside the scan; head columns sliced to what is used.
      a2 = 2 * act_dim
      wx_cat = jnp.concatenate([p["gru_x"]["w"], p["heads_x"]["w"][:, :a2]], axis=1)
      bx_cat = jnp.concatenate([p["gru_x"]["b"], p["heads_x"]["b"][:a2]])
      nxp = p["gru_x"]["w"].shape[1]
      wh_pol = {"w": p["heads"]["w"][:, :a2], "b": p["heads"]["b"][:a2]}

    def rollout_policy(h_t, obs_t):
      if not fuse_x:
        x_t, new_h = agent_cont.cell(p, h_t, obs_t)
        return new_h, agent_cont.policy(p, x_t, new_h, act_dim)
      x_t = agent_cont.apply_mlp(agent_cont._clip_obs(obs_t), p["torso"])
      xcat = jnp.einsum("...i,io->...o", x_t, wx_cat) + bx_cat
      new_h = agent_cont._dagent.gru_from_pre(xcat[..., :nxp], dense(h_t, p["gru_h"]), h_t)
      head = dense(new_h, wh_pol) + xcat[..., nxp:]
      mu = jnp.tanh(head[..., :act_dim])
      log_std = jnp.clip(head[..., act_dim:a2] + p["log_std_init"], -4.0, 1.0)
      return new_h, {"mu": mu, "log_std": log_std}

    # scripted-launch blending (scan-side): the blended/executed action is what
    # gets recorded in the rollout trajectory, so memory associates the TRUE
    # torque sequence with its rewards -- the env-side override variant poisoned
    # this association by recording pre-blend noise actions.  counter tracks
    # per-episode step index; resets on termination.
    import os as _osct
    _fade = float(_osct.environ.get("LAUNCH_FADE", "0"))
    _script = None
    if _fade > 0.0:
      _sp = _osct.environ.get("LAUNCH_SCRIPT_PATH", "")
      if _sp and _osct.path.exists(_sp):
        import numpy as _npct
        _script = _npct.asarray(_npct.load(_sp), dtype=_npct.float32)

    def rollout_step(scan_carry, inp):
      env_rng, eps = inp
      env_state_t, obs_t, h_t, counter = scan_carry
      new_h, pol_t = rollout_policy(h_t, obs_t)
      action = jnp.clip(pol_t["mu"] + jnp.exp(pol_t["log_std"]) * eps, -1.0, 1.0)  # == sample_action
      if _script is not None:
        _sc = jnp.asarray(_script)
        _idx = jnp.clip(counter.astype(jnp.int32), 0, _sc.shape[0] - 1)
        _sa = _sc[_idx]
        _inwin = (counter < _sc.shape[0]).astype(jnp.float32)[:, None]
        _w = _fade * _inwin
        action = (1.0 - _w) * action + _w * _sa
      new_env_state, next_obs, reward, terminal = env_step_impl(env_rng, env_state_t, action)
      h_next = jnp.where(terminal[:, None], jnp.zeros_like(new_h), new_h)
      counter_next = jnp.where(terminal > 0.5, jnp.zeros_like(counter), counter + 1.0)
      return (new_env_state, next_obs, h_next, counter_next), (obs_t, new_h, action, reward, terminal)

    _counter0 = jnp.zeros((obs.shape[0],), dtype=jnp.float32)
    (new_env_state, final_obs, final_h, _counterf), traj = jax.lax.scan(
        rollout_step, (env_state, obs, h, _counter0), (env_rngs, eps_all))
    observations, hs, actions, rewards, terminal = traj
    outs = agent_cont.heads(p, agent_cont.apply_mlp(agent_cont._clip_obs(observations), p["torso"]), hs, observations, act_dim)

    # encode executed continuous actions into the memory key space (concat exact+smooth)
    # (state half, action half) of encode_taken_key: the state half is the same
    # normalized state key the probe keys use (identical expression).
    taken_keys = (outs["key_state"], agent_cont.encode_action(p, actions))

    outs = dict(outs)
    outs["obs"] = observations  # expose raw observations to the rule (oracle diagnostics, obs-conditioned targets)
    outs_for_rule = jax.tree.map(jax.lax.stop_gradient, outs)
    meta_out, new_memory = rule_impl.apply_rule(
        rule_params, memory, outs_for_rule, actions, rewards, terminal, taken_keys=taken_keys)

    # kernel weights for the z-target mixing (same tau as the rule uses)
    tau = jnp.exp(jnp.clip(rule_params.get("kernel_tau", jnp.asarray(0.0, dtype=jnp.float32)), -4.0, 4.0)) + 1e-3
    weights = rule_impl.kernel_weights(actions, outs_for_rule["probes"], tau)
    eff_lr = inner_lr * rule_impl.inner_lr_multiplier(rule_params)

    prune = tuple(k for k, c in (("y", y_cost), ("z", z_cost)) if isinstance(c, (int, float)) and c == 0)

    def batch_loss(p_inner, hint):
      # Batched replay: only the GRU recurrence is sequential (agent.gru_scan VJP).
      replay_outs = agent_cont.replay(p_inner, observations, h, terminal, act_dim, hint=hint)
      # A static zero loss weight gives those heads an exactly-zero gradient: cut them out
      # of the backward pass (forward/loss value unchanged).
      replay_outs = dict(replay_outs) | {k: jax.lax.stop_gradient(replay_outs[k]) for k in prune}
      loss, _ = rule_impl.agent_loss(
          replay_outs, actions, rewards, meta_out,
          pi_cost=pi_cost, y_cost=y_cost, z_cost=z_cost, backprop=False, weights=weights)
      return loss

    def epoch_update(p_e, opt_e, hint):
      loss, grads = jax.value_and_grad(batch_loss)(p_e, hint)
      p_e, opt_e = adam_flat(p_e, grads, opt_e, lr=eff_lr)
      return (p_e, opt_e), loss

    # Epoch 0 replays exactly the parameters the rollout used, so its hidden
    # states are the rollout's own (hint: no forward recurrence needed).
    if epochs == 0:  # same as the original scan over arange(0): no update, NaN mean loss
      losses = jnp.zeros((0,), dtype=jnp.float32)
    else:
      (p, opt_state), loss0 = epoch_update(p, opt_state, hs)
    if epochs > 1:
      (p, opt_state), losses = jax.lax.scan(
          lambda c, _: epoch_update(c[0], c[1], None), (p, opt_state), jnp.arange(epochs - 1))
      losses = jnp.concatenate([loss0[None], losses])
    elif epochs == 1:
      losses = loss0[None]
    do_validate = ((step_index % validation_stride) == 0) | (step_index == (rngs.shape[0] - 1))
    val = jax.lax.cond(do_validate, validation_fn, lambda x: jnp.nan, p)
    return (p, opt_state, new_env_state, final_obs, final_h, new_memory), (val, jnp.mean(losses))

  indices = jnp.arange(rngs.shape[0])
  (p, opt_f, *rest), ys = jax.lax.scan(step, init, (rngs, indices))
  opt_out = {"m": dict(opt_state["m"]) | unflat(opt_f["m"]),
             "v": dict(opt_state["v"]) | unflat(opt_f["v"]), "t": opt_f["t"]}
  return (p, opt_out, *rest), ys
