"""Continuous-action episodic-memory update rule (probe-action variant).

Architecturally identical to rule_episodic with one generalization: the discrete
taken-action index is replaced by kernel-proximity weights of the executed
continuous action against the agent's probe actions.  Every per-action feature,
credit term, and value lookup becomes a kernel-weighted mixture over probes --
dimensionality and meta-learned parameter layout are unchanged, so the same
init/discovery machinery applies.  Memory writes use keys of the true executed
continuous action (encoded with the agent's act_enc), so the associative memory
is a genuine continuous-action memory that probes query by key similarity.
"""

from __future__ import annotations

import os
import jax
import jax.numpy as jnp

from .core import dense, categorical_kl, sign_log
from .rule_episodic import (init_params, initial_memory, reverse_linear_memory,
                            inner_lr_multiplier, TOPK, ACCUM_WRITE, ITER_READS, KEY_EMA, attend_fp32)


def attend_bm(qb4, keys, vals, logmass, temp, read):
  """attend_fp32 for a query already in batch-major (B,T,A,K) layout, plus the
  val_read projection of the retrieved values evaluated in that layout (one fewer
  (T,B,A,V) relayout copy).  Same softmax ops as attend_fp32.
  Returns (val, conf, val_score) in (T,B,A,...) layout."""
  b, t, a, k = qb4.shape
  qb = qb4.reshape(b, t * a, k)
  sim = jnp.einsum("bqk,bmk->bqm", qb, keys.astype(jnp.float32))
  scores = temp * sim + logmass[:, None, :]
  attn = jax.nn.softmax(scores, axis=-1)
  val = jnp.einsum("bqm,bmv->bqv", attn, vals.astype(jnp.float32))
  conf = jnp.max(attn, axis=-1)
  vs = dense(val, read)[..., 0]
  tr = lambda x: jnp.swapaxes(x.reshape((b, t, a) + x.shape[2:]), 0, 1)
  return tr(val), tr(conf)[..., None], tr(vs)


def kernel_weights(actions, probes, tau):
  """Soft proximity of taken continuous actions to probe actions.

  actions: (T,B,act_dim) executed continuous actions.
  probes:  (T,B,P,act_dim) probe positions.
  returns: (T,B,P) weights, sharpness controlled by tau (meta-learned).
  """
  d2 = jnp.sum((actions[:, :, None, :] - probes) ** 2, axis=-1)  # (T,B,P)
  return jax.nn.softmax(-d2 / tau, axis=-1)


def klookup(x, w):
  """Kernel-weighted mixture over the probe axis: x (T,B,P,F), w (T,B,P) -> (T,B,F)."""
  return jnp.sum(x * w[..., None], axis=-2)


def build_features(agent_out, actions, rewards, terminal, weights):
  logits = agent_out["logits"]
  probs = jax.nn.softmax(logits, axis=-1)
  logp = jax.nn.log_softmax(logits, axis=-1)
  z_taken = klookup(agent_out["z"], weights)
  z_mean = jnp.sum(probs[..., None] * agent_out["z"], axis=-2)
  entropy = -jnp.sum(probs * logp, axis=-1)
  logp_taken = jnp.sum(logp * weights, axis=-1)
  prob_taken = jnp.sum(probs * weights, axis=-1)
  max_prob = jnp.max(probs, axis=-1)
  top2, _ = jax.lax.top_k(probs, 2)
  margin = top2[..., 0] - top2[..., 1]
  num_actions = logits.shape[-1]
  action_scale = jnp.log(jnp.asarray(num_actions, dtype=jnp.float32)) * jnp.ones_like(entropy)

  return jnp.concatenate([
      sign_log(rewards)[..., None],
      terminal[..., None].astype(jnp.float32),
      entropy[..., None],
      logp_taken[..., None],
      prob_taken[..., None],
      max_prob[..., None],
      margin[..., None],
      action_scale[..., None],
      z_taken,
      z_mean,
  ], axis=-1)


def apply_rule(params, memory, agent_out, actions, rewards, terminal, taken_keys=None):
  """actions: (T,B,act_dim) continuous.  taken_keys: (T,B,key_in_dim) encoded keys
  of the executed actions; falls back to kernel-mixed probe keys when absent."""
  if not isinstance(memory, dict):
    memory = {"vec": memory, "assoc": None, "mass": None}
  vec_memory = memory["vec"]
  clock = memory.get("clock", jnp.zeros((vec_memory.shape[0],), dtype=jnp.float32))
  clock = clock.astype(jnp.float32)
  clk1 = jnp.log1p(clock) / jnp.log1p(jnp.asarray(100.0, dtype=jnp.float32))

  tau = jnp.exp(jnp.clip(params.get("kernel_tau", jnp.asarray(0.0, dtype=jnp.float32)), -4.0, 4.0)) + 1e-3
  weights = kernel_weights(actions, agent_out["probes"], tau)  # (T,B,P)

  features = build_features(agent_out, actions, rewards, terminal, weights)
  x = jax.nn.relu(dense(features, params["in"]))
  h = reverse_linear_memory(x, params)
  if vec_memory.ndim == 1:
    modulation = jnp.tanh(dense(vec_memory, params["mem_mod"]))
    h = h * (1.0 + modulation[None, None, :])
  else:
    modulation = jnp.tanh(dense(vec_memory, params["mem_mod"]))
    h = h * (1.0 + modulation[None, :, :])
  r = jnp.tanh(dense(h, params["mix_u"])) * jax.nn.sigmoid(dense(h, params["mix_v"]))

  logits = agent_out["logits"]
  probs = jax.nn.softmax(logits, axis=-1)
  centered = logits - jnp.mean(logits, axis=-1, keepdims=True)
  scaled = centered / (jnp.std(centered, axis=-1, keepdims=True) + 1e-5)
  taken = weights  # soft kernel weights replace the one-hot

  key_source = agent_out.get("key", agent_out["z"])
  z_taken = klookup(agent_out["z"], weights)
  key_scale = params.get("key_in_scale", 1.0)
  key_w = params["key_in"]["w"] * (key_scale[:, None] if getattr(key_scale, "ndim", 0) == 1 else key_scale)
  # Split keys: key = [key_state (shared by all probes), key_act], so key @ W is
  # key_state @ W_top (once per (T,B)) + key_act @ W_bot -- no (T,B,P,2K) operand.
  split_keys = ("key_state" in agent_out and "key_act" in agent_out and "key" in agent_out
                and (taken_keys is None or isinstance(taken_keys, tuple)))
  if split_keys:
    kd_s = agent_out["key_state"].shape[-1]
    st_proj = jnp.einsum("...i,io->...o", agent_out["key_state"], key_w[:kd_s])
  if isinstance(taken_keys, tuple):
    tk_state, tk_act = taken_keys
    write_pre = jnp.einsum("...i,io->...o", tk_state, key_w[:tk_state.shape[-1]]) + jnp.einsum("...i,io->...o", tk_act, key_w[tk_state.shape[-1]:])
  else:
    key_taken = klookup(key_source, weights) if taken_keys is None else taken_keys
    write_pre = jnp.einsum("...i,io->...o", key_taken, key_w)
  write_key = jnp.tanh(write_pre + params["key_in"]["b"])
  raw_write_key = write_key / (jnp.linalg.norm(write_key, axis=-1, keepdims=True) + 1e-3)
  write_key = raw_write_key
  if KEY_EMA and "key_mean" in memory:
    km = memory["key_mean"].astype(write_key.dtype)
    write_key_c = write_key - km[None, :, :]
    write_key = write_key_c / (jnp.linalg.norm(write_key_c, axis=-1, keepdims=True) + 1e-3)
  decay = jax.nn.sigmoid(params["assoc_decay"])

  slot_key = memory["slot_key"]
  slot_val = memory["slot_val"]
  slot_mass = memory["slot_mass"]
  _nov_gain = params.get("nov_gain", 0.0) if isinstance(params, dict) else 0.0
  _nw_gain = params.get("novwrite_gain", 0.0) if isinstance(params, dict) else 0.0
  _wsim_raw = None
  if (isinstance(_nov_gain, jnp.ndarray) or _nov_gain != 0.0
      or isinstance(_nw_gain, jnp.ndarray) or _nw_gain != 0.0):
    _wsim_raw = jnp.einsum("tbk,bmk->tbm", write_key.astype(jnp.float32), slot_key.astype(jnp.float32))
    _live_slots = (slot_mass.astype(jnp.float32) > 1e-6)[None, :, :]
    _wsim_n = jnp.where(_live_slots, _wsim_raw, -1.0)
    novelty = 1.0 - jnp.max(_wsim_n, axis=-1)
  else:
    novelty = jnp.zeros_like(rewards)

  batch = write_key.shape[1]
  steps = write_key.shape[0]
  slots = slot_key.shape[1]
  key_dim = slot_key.shape[-1]
  value_dim = slot_val.shape[-1]
  rank = r.shape[-1]
  latent = z_taken.shape[-1]

  read_p = params.get("val_read", {"w": jnp.zeros((value_dim, 1), dtype=jnp.float32), "b": jnp.zeros((1,), dtype=jnp.float32)})
  # Batch-major query: retrieval wants (B,T*P,K); building the query from inputs
  # transposed at (T,B,P,K_act)/(T,B,K) size avoids relayouting the (T,B,P,2K) query.
  bm_query = split_keys and ITER_READS <= 1 and not (KEY_EMA and "key_mean" in memory)
  if bm_query:
    qa = jnp.einsum("tbpi,io->btpo", agent_out["key_act"], key_w[kd_s:])
    query_bm = jnp.tanh(jnp.swapaxes(st_proj, 0, 1)[:, :, None, :] + qa + params["key_in"]["b"])
    query_bm = query_bm / (jnp.linalg.norm(query_bm, axis=-1, keepdims=True) + 1e-3)
  elif split_keys:
    query = jnp.tanh(st_proj[..., None, :] + jnp.einsum("...i,io->...o", agent_out["key_act"], key_w[kd_s:])
                     + params["key_in"]["b"])
  else:
    query = jnp.tanh(jnp.einsum("...i,io->...o", key_source, key_w) + params["key_in"]["b"])
  if not bm_query:
    query = query / (jnp.linalg.norm(query, axis=-1, keepdims=True) + 1e-3)
  if KEY_EMA and "key_mean" in memory:
    kmq = memory["key_mean"].astype(query.dtype)
    query_c = query - kmq[None, :, None, :]
    query = query_c / (jnp.linalg.norm(query_c, axis=-1, keepdims=True) + 1e-3)
  temp = jnp.exp(jnp.clip(params["assoc_temp"], 0.0, 5.0))

  def retrieve(keys, vals, mass):
    return attend_fp32(query, keys, vals, jnp.log(jnp.maximum(mass.astype(jnp.float32), 1e-2)), temp)

  if bm_query:
    retrieved_old, conf_old, val_score = attend_bm(
        query_bm, slot_key, slot_val, jnp.log(jnp.maximum(slot_mass.astype(jnp.float32), 1e-2)), temp, read_p)
  else:
    retrieved_old, conf_old = retrieve(slot_key, slot_val, slot_mass)
    val_score = None
  if ITER_READS <= 1:
    # Order the slot-table scatters after the pre-write read, so XLA updates the
    # tables in place instead of copying them (identity on values).
    conf_old, slot_key = jax.lax.optimization_barrier((conf_old, slot_key))
  if ITER_READS > 1 and "qrefine" in params:
    base_query = query
    for _round in range(ITER_READS - 1):
      ref_in = jnp.concatenate([query, retrieved_old, conf_old], axis=-1)
      delta = jnp.tanh(dense(ref_in, params["qrefine"]))
      query = base_query + delta
      query = query / (jnp.linalg.norm(query, axis=-1, keepdims=True) + 1e-3)
      retrieved_old, conf_old = retrieve(slot_key, slot_val, slot_mass)
  current_prior = klookup(retrieved_old, weights)
  if val_score is None:
    val_score = dense(retrieved_old, read_p)[..., 0]
  current_scalar = klookup(val_score[..., None], weights)[..., 0]
  conf_scalar = klookup(conf_old, weights)[..., 0]
  mean_scalar = jnp.mean(val_score, axis=-1)
  policy_scalar = jnp.sum(probs * val_score, axis=-1)
  max_scalar = jnp.max(val_score, axis=-1)
  # Next-step quantities are the current-step ones shifted by one in time (zero
  # row appended), so each reduction over the probe axis is computed once.
  def _shift(v):
    return jnp.concatenate([v[1:], jnp.zeros_like(v[:1])], axis=0)
  policy_current = jnp.sum(probs[..., None] * retrieved_old, axis=-2)
  max_current = jnp.max(retrieved_old, axis=-2)
  live = (1.0 - terminal.astype(jnp.float32))[..., None]
  next_prior = _shift(policy_current) * live
  next_policy_scalar = _shift(policy_scalar) * live[..., 0]
  next_max_scalar = _shift(max_scalar) * live[..., 0]

  state_key = agent_out.get("state_key", agent_out["z"][:, :, 0, :])
  next_state_key = _shift(state_key)
  next_state_key = next_state_key * live
  value_inputs = [r, z_taken, (rewards + (params.get("nov_gain", 0.0) if isinstance(params, dict) else 0.0) * novelty)[..., None], next_state_key, current_prior, next_prior]
  width = params["val_in"]["w"].shape[0]
  if width >= rank + latent + state_key.shape[-1] + 1 + 4 * value_dim:
    realized_next = _shift(current_prior) * live
    max_next = _shift(max_current) * live
    value_inputs.extend([realized_next, max_next])
  if width >= rank + latent + state_key.shape[-1] + 1 + 7 * value_dim:
    mean_current = jnp.mean(retrieved_old, axis=-2)
    value_inputs.extend([mean_current, policy_current, max_current])
  if width >= rank + latent + state_key.shape[-1] + 9 + 7 * value_dim:
    next_realized_scalar = _shift(current_scalar)
    scalar_stats = jnp.stack([
        current_scalar, mean_scalar, policy_scalar, max_scalar,
        next_policy_scalar, next_max_scalar, conf_scalar, next_realized_scalar * live[..., 0]], axis=-1)
    value_inputs.append(scalar_stats)
  write_val = jnp.tanh(dense(jnp.concatenate(value_inputs, axis=-1), params["val_in"]))
  # Grounded reward channel: channel 0 of every written value IS tanh(reward) by
  # construction.  Value inference then starts from the true nonparametric
  # reward regression rather than noise, and meta-learning shapes corrections
  # instead of having to discover the reward channel from nothing (the discrete
  # program needed many discovery waves to learn corr(write,reward)=0.73).
  write_val = write_val.at[..., 0].set(jnp.tanh(rewards))
  # grounded return-to-go channel: channel 1 is tanh of the discounted future
  # return -- dense-reward physics integrates into true action values without
  # any bootstrapping.  Computed causally backward through the horizon.
  _gamma = 0.95
  _t = jnp.arange(rewards.shape[0], dtype=jnp.float32)
  _disc = jnp.power(_gamma, _t)
  # reverse cumsum: return_t = sum_{k>=t} gamma^(k-t) r_k
  _dr = rewards * _disc[:, None]
  _cumrev = jnp.cumsum(_dr[::-1], axis=0)[::-1]
  _ret = _cumrev / jnp.maximum(_disc[:, None], 1e-9)
  write_val = write_val.at[..., 1].set(jnp.tanh(_ret * 0.2))  # scaled: physics returns are O(1-10), raw tanh saturates and destroys contrast

  pos = (memory["ptr"][:, None] + jnp.arange(steps, dtype=jnp.int32)[None, :]) % slots
  flat_batch = jnp.arange(batch, dtype=jnp.int32)[:, None]

  if "write_gate" in params:
    gate_inputs = jnp.concatenate([
        conf_scalar[..., None], current_scalar[..., None], rewards[..., None],
        terminal.astype(jnp.float32)[..., None], r,
    ], axis=-1)
    write_mass = jax.nn.sigmoid(dense(gate_inputs, params["write_gate"]))[..., 0]
  else:
    write_mass = jnp.ones((steps, batch), dtype=jnp.float32)
  if isinstance(_nw_gain, jnp.ndarray) or _nw_gain != 0.0:
    write_mass = write_mass * ((1.0 - _nw_gain) + _nw_gain * novelty)

  wk = jnp.nan_to_num(jnp.transpose(write_key, (1, 0, 2)).reshape((-1, key_dim)), nan=0.0, posinf=0.0, neginf=0.0).astype(slot_key.dtype)
  wv = jnp.nan_to_num(jnp.transpose(write_val, (1, 0, 2)).reshape((-1, value_dim)), nan=0.0, posinf=0.0, neginf=0.0).astype(slot_val.dtype)
  wm = jnp.nan_to_num(jnp.transpose(write_mass, (1, 0)).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0).astype(slot_mass.dtype)
  decayed_mass = (decay * slot_mass.astype(jnp.float32)).astype(slot_mass.dtype)
  flat_pos = (flat_batch * slots + pos).reshape(-1)

  new_slot_key = slot_key.reshape((-1, key_dim)).at[flat_pos].set(wk).reshape(slot_key.shape)
  new_slot_val = slot_val.reshape((-1, value_dim)).at[flat_pos].set(wv).reshape(slot_val.shape)
  new_slot_mass = decayed_mass.reshape(-1).at[flat_pos].set(wm).reshape(slot_mass.shape)
  new_ptr = (memory["ptr"] + steps + 1) % slots
  if bm_query:
    retrieved_new, conf_new, val_score_new = attend_bm(
        query_bm, new_slot_key, new_slot_val, jnp.log(jnp.maximum(new_slot_mass.astype(jnp.float32), 1e-2)), temp, read_p)
  else:
    retrieved_new, conf_new = retrieve(new_slot_key, new_slot_val, new_slot_mass)
    val_score_new = dense(retrieved_new, read_p)[..., 0]

  pi_scale = params.get("pi_in_scale", 1.0)
  pi_w = params["pi_in"]["w"] * (pi_scale[:, None] if getattr(pi_scale, "ndim", 0) == 1 else pi_scale)
  R = r.shape[-1]
  # pi_in rows: [rb | taken*rb | (1-taken)*rb | action_feat].  rb is r broadcast over
  # probes, so its three blocks are one (T,B,R)x(R,3O) GEMM, combined per probe with
  # the kernel weight; with split keys the state-key rows are applied per (T,B) too.
  r3 = jnp.einsum("...i,iko->...ko", r, pi_w[:3 * R].reshape(3, R, -1).transpose(1, 0, 2))
  base_pre = r3[..., 0, :]
  af_w = pi_w[3 * R:]
  n_pre = 3 + agent_out["z"].shape[-1]  # probs, scaled, taken, z
  if split_keys:
    base_pre = base_pre + jnp.einsum("...i,io->...o", agent_out["key_state"], af_w[n_pre:n_pre + kd_s])
    key_feat = agent_out["key_act"]
    af_w = jnp.concatenate([af_w[:n_pre], af_w[n_pre + kd_s:]], axis=0)
  else:
    key_feat = key_source
  action_feat = jnp.concatenate([
      probs[..., None],
      scaled[..., None],
      taken[..., None],
      agent_out["z"],
      key_feat,
      retrieved_old,
      retrieved_new,
      conf_old,
      conf_new,
  ], axis=-1)
  pm_w = params["pi_mem"]["w"]
  # pi_mem is linear in [retrieved_old, retrieved_new, conf_old, conf_new] (the last
  # rows of action_feat) plus per-probe scalars: it rides along as one extra output
  # column of the action-feature GEMM instead of its own (T,B,P,2V+6) concat.
  ride = pm_w.shape == (2 * value_dim + 6, 1)
  if ride:
    nv = 2 * value_dim + 2
    col = jnp.concatenate([jnp.zeros((af_w.shape[0] - nv, 1), af_w.dtype), pm_w[:nv]], axis=0)
    af_out = jnp.einsum("...i,io->...o", action_feat, jnp.concatenate([af_w, col], axis=1))
    af_pi = af_out[..., :-1]
    clk_c = clk1[None, :, None]
    mem_score = (af_out[..., -1] + val_score * pm_w[nv, 0] + val_score_new * pm_w[nv + 1, 0]
                 + conf_old[..., 0] * clk_c * pm_w[nv + 2, 0] + conf_new[..., 0] * clk_c * pm_w[nv + 3, 0]
                 + params["pi_mem"]["b"][0])
  else:
    af_pi = jnp.einsum("...i,io->...o", action_feat, af_w)
  pi_pre = (base_pre[..., None, :] + taken[..., None] * r3[..., None, 1, :]
            + (1.0 - taken[..., None]) * r3[..., None, 2, :] + af_pi)
  pi_h = jax.nn.relu(pi_pre + params["pi_in"]["b"])
  if not ride:
    mem_input = jnp.concatenate([retrieved_old, retrieved_new, conf_old, conf_new, val_score[..., None], val_score_new[..., None]], axis=-1)
    if pm_w.shape[0] in (2 * value_dim + 4, 2 * value_dim + 6):
      clk_conf = clk1[None, :, None, None]
      mem_input = jnp.concatenate([mem_input, conf_old * clk_conf, conf_new * clk_conf], axis=-1)
    mem_score = dense(mem_input, params["pi_mem"])[..., 0]
  pi_raw = dense(pi_h, params["pi_out"])[..., 0] + mem_score
  pi_raw = pi_raw - jnp.mean(pi_raw, axis=-1, keepdims=True)
  _rms = jnp.sqrt(jnp.mean(jnp.square(pi_raw), axis=-1, keepdims=True) + 1e-8)
  _cd = params.get("_contrast_dir", True) if isinstance(params, dict) else True
  _ds = params.get("_dirscale", 4.0) if isinstance(params, dict) else 4.0
  direction = jnp.where(jnp.asarray(_cd, dtype=jnp.bool_),
                        pi_raw / (_ds + _rms), pi_raw / (_rms + 1e-3))
  gain_input = r
  gw = params["pi_gain"]["w"].shape[0]
  if gw >= r.shape[-1] + 1:
    gain_input = jnp.concatenate([r, jnp.broadcast_to(clk1[None, :, None], r.shape[:-1] + (1,))], axis=-1)
  if gw >= r.shape[-1] + 5:
    std_val_new = jnp.std(val_score_new, axis=-1)
    mean_conf = jnp.mean(conf_new, axis=-2)[..., 0] if conf_new.ndim == 4 else jnp.mean(conf_new, axis=-1)[..., 0]
    sat = (max_scalar - mean_scalar)
    clk_b = jnp.broadcast_to(clk1[None, :, None], r.shape[:-1] + (1,))
    stats = jnp.stack([std_val_new, mean_conf, sat, conf_scalar], axis=-1)
    gain_input = jnp.concatenate([r, clk_b, stats], axis=-1)
  gain = jax.nn.softplus(dense(gain_input, params["pi_gain"]))[..., 0]
  # Grounded probe values: channel 0 of the retrieval is the kernel-smoothed
  # mean tanh(reward) of executed actions near each probe -- the nonparametric
  # probe-value regression.  Added with a meta-learned gain; meta-learning can
  # shrink it to zero if the learned readout does better, so expressiveness is
  # unchanged but the zero point is sane.
  _gg = params.get("ground_gain", 8.0) if isinstance(params, dict) else 8.0
  grounded = retrieved_new[..., 0]
  grounded = grounded - jnp.mean(grounded, axis=-1, keepdims=True)
  pi = gain[..., None] * direction + jnp.asarray(_gg, dtype=jnp.float32) * grounded

  y = dense(r, params["y"])
  z = dense(r, params["z"])
  y = y - jnp.mean(y, axis=-1, keepdims=True)
  z = z - jnp.mean(z, axis=-1, keepdims=True)
  # memory-as-critic TD bootstrapping: use the return-to-go channel (kernel-
  # smoothed nonparametric value inference) as V(s); advantages become
  # r + gamma V(s') - V(s) rather than raw monte-carlo returns.  TD_WEIGHT
  # interpolates: 0 = pure MC (baseline), 1 = pure memory-critic.
  if value_dim > 1:
    _V = jnp.mean(retrieved_new[..., 1], axis=-1)
  else:
    _V = jnp.zeros_like(rewards)
  _Vn = jnp.concatenate([_V[1:], _V[-1:]], axis=0)
  _td = rewards + 0.95 * 5.0 * _Vn - 5.0 * _V  # invert tanh scale ~ /0.2
  _td = _td - jnp.mean(_td, axis=1, keepdims=True)
  _mc = _ret - jnp.mean(_ret, axis=1, keepdims=True)
  import os as _os
  _tdw = params.get("td_weight", float(_os.environ.get("TD_WEIGHT", "0.0"))) if isinstance(params, dict) else 0.0
  _tdw = jnp.clip(jnp.asarray(_tdw, dtype=jnp.float32), 0.0, 1.0)
  _adv = (1.0 - _tdw) * _mc + _tdw * _td
  out = {"pi": pi, "y": y, "z": z, "readout": r, "features": features,
         "adv_taken": _adv,
         "awr_temp": params.get("awr_temp", 0.3) if isinstance(params, dict) else 0.3,
         "ret_probe": retrieved_new[..., 1] if value_dim > 1 else current_scalar,
         "retrieved_old": retrieved_old, "retrieved_new": retrieved_new,
         "conf_old": conf_old, "conf_new": conf_new, "val_score": val_score, "val_score_new": val_score_new,
         "write_val": write_val, "write_key": write_key}

  if vec_memory.ndim == 1:
    mem_in = jnp.mean(x, axis=(0, 1))
  else:
    mem_in = jnp.mean(x, axis=0)
  new_vec = jnp.tanh(dense(mem_in, params["mem_in"]) + dense(vec_memory, params["mem_rec"]))
  if KEY_EMA and "key_mean" in memory:
    rollout_mean = jnp.mean(raw_write_key, axis=0)
    new_key_mean = 0.9 * memory["key_mean"].astype(jnp.float32) + 0.1 * rollout_mean.astype(jnp.float32)
  else:
    new_key_mean = memory.get("key_mean", jnp.zeros((write_key.shape[1], write_key.shape[-1]), dtype=jnp.float32))
  new_memory = {"vec": new_vec, "slot_key": new_slot_key, "slot_val": new_slot_val,
                "slot_mass": new_slot_mass, "ptr": new_ptr, "clock": clock + 1.0,
                "key_mean": new_key_mean}
  return out, new_memory


def agent_loss(agent_out, actions, rewards, meta_out,
               pi_cost=1.0, y_cost=1.0, z_cost=1.0, backprop: bool = False, weights=None):
  """Same loss form as the discrete system: categorical KL over the probe axis,
  where logits are the probe-affinity logits implied by the Gaussian policy.
  Training them shapes the continuous policy mean/std directly."""
  logits = agent_out["logits"]
  y = agent_out["y"]
  if weights is None:
    z_taken = agent_out["z"][:, :, 0, :]  # fallback, unused in practice
  else:
    z_taken = klookup(agent_out["z"], weights)
  if backprop:
    pi_target, y_target, z_target = meta_out["pi"], meta_out["y"], meta_out["z"]
  else:
    pi_target = jax.lax.stop_gradient(meta_out["pi"])
    y_target = jax.lax.stop_gradient(meta_out["y"])
    z_target = jax.lax.stop_gradient(meta_out["z"])
  if "mu" in agent_out and "probes" in agent_out:
    # Continuous mixture-NLL: pi_target is a categorical distribution over probe
    # positions; the induced action-space target is that mixture (probes as point
    # masses).  Cross-entropy with the policy Gaussian is the sum of per-probe
    # Gaussian NLLs -- this respects probe POSITIONS in action space (nearby
    # probes are interchangeable), unlike a categorical KL over probe indices,
    # whose geometry is degenerate for continuous control (collapses variance
    # onto the nearest probe).
    mu = agent_out["mu"]
    log_std = agent_out["log_std"]
    probes = agent_out["probes"]
    w = jax.nn.softmax(pi_target, axis=-1)  # (T,B,P) target probe weights
    # Categorical KL over probe-affinity logits -- the exact discrete loss form.
    # Measured decisive against both alternatives on oracle targets: converges
    # to regret 0.02 where weighted regression plateaus at 0.082 (convex
    # combination targets centralize the policy toward the action-space mean)
    # and mixture-NLL corrupts the variance channel.  Sharpening variance onto
    # the correct probe is correct convergence behavior, not a degeneracy.
    # fixed-variance probe-affinity logits: let mu carry all adaptation.
    # Measured: free-variance catkl collapses variance prematurely, destroying
    # state-dependent modulation (ctrack oracle degraded 0.16 -> 0.32); fixed
    # variance stops the poison while preserving convergence geometry.
    fixed_var = jnp.asarray(0.14, dtype=jnp.float32)
    d2f = jnp.sum((mu[:, :, None, :] - probes) ** 2, axis=-1)
    logits_fixed = -d2f / (2.0 * fixed_var)
    pi_loss = jnp.asarray(float(os.environ.get('CATKL_WEIGHT', '1.0')), dtype=jnp.float32) * categorical_kl(pi_target, logits_fixed)
    # AWR continuous refinement: regression toward executed actions weighted by
    # their inferred advantage.  Probe targets quantize fatally in high-dim
    # action spaces (measured floor 0.177 for 16 probes in 4d; hopeless in
    # humanoid 17d); continuous regression has no quantization.  The advantage
    # transformation is meta-learned through the rule's scalar channels.
    if actions is not None and actions.ndim == mu.ndim:
      adv = meta_out.get("adv_taken", None)
      if adv is not None:
        adv = jax.lax.stop_gradient(adv)
        # correct broadcasting: adv may be (T,B) while mu is (T,B,A)
        while adv.ndim < mu.ndim - 1:
          adv = adv[..., None]
        adv = jnp.reshape(adv, mu.shape[:-1])
        adv_c = adv - jnp.mean(adv, axis=1, keepdims=True)
        _awr_temp = meta_out.get("awr_temp", 0.3)
        awr_w = jnp.minimum(jnp.exp(adv_c / _awr_temp), 3.0)
        awr_w = awr_w / (jnp.mean(awr_w, axis=1, keepdims=True) + 1e-9)
        sqerr_a = jnp.sum((mu - jax.lax.stop_gradient(actions)) ** 2, axis=-1)
        pi_loss = pi_loss + awr_w * sqerr_a
  y_loss = categorical_kl(y_target, y)
  z_loss = categorical_kl(z_target, z_taken)
  total = pi_cost * pi_loss + y_cost * y_loss + z_cost * z_loss
  loss = jnp.mean(total)
  probs = jax.nn.softmax(logits, axis=-1)
  entropy = -jnp.sum(probs * jax.nn.log_softmax(logits, axis=-1), axis=-1)
  return loss, {
      "loss": loss,
      "pi_loss": jnp.mean(pi_loss),
      "y_loss": jnp.mean(y_loss),
      "z_loss": jnp.mean(z_loss),
      "entropy": jnp.mean(entropy),
  }
