"""Privileged oracle bootstrap for causal episodic-memory update rules.

On procedurally generated finite MDPs, exact optimal action-values are
computable, so the causal rule can be distilled to write/retrieve normalized
action advantages and orient its policy targets toward them.  Oracle values are
a discovery-time teacher only: the produced rule is causal, deployment-faithful,
and never receives oracle values as input.

This is stage 1 of the NanoDisco discovery pipeline.  It trains every rule
tensor (nothing oracle-specific is wired into the architecture; supervision only
shapes the learned compressor/readout).  Cost is minutes on a single GPU,
orders of magnitude cheaper than gradient/ES meta-training from scratch.
"""
from __future__ import annotations

import time
import pickle
import numpy as np
import jax
import jax.numpy as jnp

from nanodisco import mdps, agent as compact_agent
from nanodisco.core import Adam, dense, init_dense


def oracle_bootstrap(rule_impl, agent_params, rule_params, memconfig,
                     env=None, qtab=None, steps=500, seq=32, batch=64,
                     horizon=20, num_actions=4, hidden=32, seed=44,
                     lr_schedule=(4e-3, 1.5e-3, 5e-4), lr_breaks=(220, 400),
                     log=True, out_path=None):
  """Run privileged oracle bootstrap; returns (best_rule_params, aux_probes, info)."""
  if env is None:
    env = mdps.init(batch, num_states=16, num_actions=num_actions, horizon=horizon,
                    obs_dim=16, seed=seed)
  if qtab is None:
    qtab, _ = mdps.q_tables(env, gamma=0.99)
  qtab = jnp.array(qtab)
  B = env["batch_size"]; T = horizon; A = env["num_actions"]
  HID = int(agent_params["gru_h"]["w"].shape[0])

  env_step = mdps.Stepper(env)  # also exposes noise/given_noise: rollout RNG hoisted out of the scan

  def rollout(ap, rng):
    es, obs, _, _ = mdps.reset(rng, env)
    h = compact_agent.initial_state(B, HID)
    def step(carry, k):
      es, obs, h = carry
      out, nh = compact_agent.forward(ap, h, obs, A)
      act = jax.random.categorical(k, out["logits"], axis=-1).astype(jnp.int32)
      es2, obs2, r, term = env_step(k, es, act)
      nh = jnp.where(term[:, None], jnp.zeros_like(nh), nh)
      return (es2, obs2, nh), (out, act, r, term, es[:, 0], es[:, 1])
    _, traj = jax.lax.scan(step, (es, obs, h), jax.random.split(rng, T))
    return traj
  rollout = jax.jit(rollout)

  rng = jax.random.PRNGKey(992)
  k1, k2, k3, k4 = jax.random.split(rng, 4)
  value_dim = memconfig.get("value_dim", 64)
  state_key_dim = memconfig.get("state_key_dim", 32)
  qprobe = (init_dense(k1, value_dim, 1, scale=0.1), init_dense(k2, value_dim, 1, scale=0.1))
  aprobe = (init_dense(k3, value_dim, 2 + state_key_dim, scale=0.1), init_dense(k4, value_dim, 2 + state_key_dim, scale=0.1))
  rank = rule_params["pi_in"]["w"].shape[1]
  rprobe = init_dense(jax.random.split(k4)[1], rank, 2 + state_key_dim, scale=0.1)
  rm = rule_impl.initial_memory(12, B, **{k: v for k, v in memconfig.items() if k in ("value_dim", "slots", "key_dim", "storage_dtype")})

  idx = jnp.arange(B)

  def lookup(x, a):
    return jnp.take_along_axis(x, a[..., None, None], axis=-2)[..., 0, :]

  def causal_target(rewards, term):
    def back(carry, x):
      rew, te = x
      g = rew + 0.99 * (1.0 - te.astype(jnp.float32)) * carry
      return g, g
    _, rets = jax.lax.scan(back, jnp.zeros((rewards.shape[1],), dtype=jnp.float32),
                           (rewards, term), reverse=True)
    return jnp.stack([rewards, rets / 3.0], axis=-1)

  def one_loss(rp, probes, memory, traj):
    qp, apx, rpbx = probes
    outs, acts, r, term, states, times = traj
    meta, newmem = rule_impl.apply_rule(rp, memory, outs, acts, r, term)
    q = qtab[idx, times, states]
    adv = q - jnp.mean(q, axis=-1, keepdims=True)
    adv_all = qtab - jnp.mean(qtab, axis=-1, keepdims=True)
    qscale = jnp.sqrt(jnp.mean(jnp.square(adv_all))) + 1e-3
    qn = adv / (qscale + 1e-3)
    qn = jax.lax.stop_gradient(qn)
    qo = dense(meta["retrieved_old"], qp[0])[..., 0]
    qn_pred = dense(meta["retrieved_new"], qp[1])[..., 0]
    q_written = jnp.take_along_axis(qn, acts[..., None], axis=-1)[..., 0]
    write_scalar = dense(meta["write_val"], rp["val_read"])[..., 0]
    write_loss = jnp.mean(jnp.square(write_scalar - q_written))
    qloss = (0.25 * (jnp.mean(jnp.square(qo - qn)) + jnp.mean(jnp.square(qn_pred - qn)))
             + 0.75 * (jnp.mean(jnp.square(meta["val_score"] - qn)) + jnp.mean(jnp.square(meta["val_score_new"] - qn)))
             + write_loss)
    oracle_p = jax.nn.softmax(2.0 * qn, axis=-1)
    pi_ce = -jnp.mean(jnp.sum(oracle_p * jax.nn.log_softmax(meta["pi"], axis=-1), axis=-1))
    causal = causal_target(r, term)
    sk = outs.get("state_key", outs["z"][:, :, 0, :])
    nsk = jnp.concatenate([sk[1:], jnp.zeros_like(sk[:1])], axis=0) * (1.0 - term.astype(jnp.float32))[..., None]
    ctarget = jnp.concatenate([causal, nsk], axis=-1)
    ro = lookup(meta["retrieved_old"], acts)
    rn = lookup(meta["retrieved_new"], acts)
    predo = dense(ro, apx[0]); predn = dense(rn, apx[1])
    tw = jnp.concatenate([jnp.ones((2,)), 0.2 * jnp.ones((state_key_dim,))])
    closs = jnp.mean(tw * jnp.square(predo - jax.lax.stop_gradient(ctarget))) + jnp.mean(tw * jnp.square(predn - jax.lax.stop_gradient(ctarget)))
    rpred = dense(meta["readout"], rpbx)
    closs = closs + jnp.mean(tw * jnp.square(rpred - jax.lax.stop_gradient(ctarget)))
    wo = jax.lax.stop_gradient(1.0 - meta["conf_old"][..., 0])
    wn = jax.lax.stop_gradient(1.0 - meta["conf_new"][..., 0])
    neutral = 0.05 * (jnp.mean(wo * jnp.square(qo)) + jnp.mean(wn * jnp.square(qn_pred)))
    loss = qloss + 2.0 * pi_ce + 0.2 * closs + neutral
    aux = {"qloss": qloss, "pi_ce": pi_ce, "closs": closs, "neutral": neutral}
    return loss, (newmem, aux)

  def loss_fn(params, trajs):
    rp, probes = params
    def seq_step(mem, traj):
      l, (newmem, aux) = one_loss(rp, probes, mem, traj)
      return newmem, (l, aux)
    _, (ls, auxs) = jax.lax.scan(seq_step, rm, trajs)
    return jnp.mean(ls), jax.tree.map(lambda x: jnp.mean(x, axis=0), auxs)
  lg = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))

  params = (rule_params, (qprobe, aprobe, rprobe))
  opt = Adam.init(params)
  if log:
    print("oracle bootstrap compile", flush=True)
  t0 = time.time(); losses = []; best = 1e9; bestparams = params
  for i in range(steps):
    keys = jax.random.split(jax.random.PRNGKey(7000 + i), seq + 1)
    trajs = jax.tree.map(lambda *x: jnp.stack(x), *[rollout(agent_params, keys[j + 1]) for j in range(seq)])
    (loss, aux), gr = lg(params, trajs)
    lr = lr_schedule[0] if i < lr_breaks[0] else (lr_schedule[1] if i < lr_breaks[1] else lr_schedule[2])
    params, opt = Adam.update(params, gr, opt, lr=lr)
    f = float(loss); losses.append(f)
    if f < best:
      best = f; bestparams = params
    if log and i in (0, 1, 10, 100, 220, 400, steps - 1):
      print(i, f, {k: float(v) for k, v in aux.items()}, time.time() - t0, flush=True)
  rp, (qprobe, aprobe, rprobe) = bestparams
  info = {"losses": losses, "seconds": time.time() - t0}
  result = {"rule": jax.device_get(rp), "qvalue_probe": jax.device_get(qprobe),
            "qmem_probe": jax.device_get(aprobe), "readout_probe": jax.device_get(rprobe),
            "agent": jax.device_get(agent_params), "env_seed": seed,
            "memconfig": dict(memconfig),
            "config": dict(B=B, T=T, A=A, HID=HID)}
  if out_path:
    pickle.dump(result, open(out_path, "wb"))
  return result, info
