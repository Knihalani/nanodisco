"""Compact recurrent actor with factorized action-conditional predictions."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .core import init_dense, dense, apply_mlp, init_mlp


def init_params(rng, obs_dim: int, num_actions: int, hidden: int = 96, latent: int = 16,
                rank: int = 8, torso=(128,), key_dim: int | None = None, key_mode: int = 1,
                time_bins: int = 128, key_src: str = "obs", key_center: bool = False):
  keys = jax.random.split(rng, 10)
  if key_dim is None:
    key_dim = latent
  head_dim = num_actions + 2 * latent + rank
  # key_src "torso": key memory from torso features rather than raw observations.
  # Random projections of sparse high-dimensional observations concentrate (keys
  # collapse to near-identical, measured cos 0.7-0.9 on pixel envs vs 0.22 on MDPs),
  # destroying memory discrimination; torso features are dense and task-adapted.
  key_obs = init_dense(keys[5], torso[-1] if key_src == "torso" else obs_dim, key_dim)
  if key_mode == 1:
    # Legacy concatenated keys: keep the phase coordinate out of the state part.
    key_obs = {"w": key_obs["w"].at[-1].set(0.0), "b": key_obs["b"]}
  else:
    # Bound keys: state identity and phase are multiplicative, so the phase
    # coordinate must not leak in additively through the state projection.
    key_obs = {"w": key_obs["w"].at[-1].set(0.0), "b": key_obs["b"]}
  key_action = jnp.linalg.qr(jax.random.normal(keys[6], (key_dim, key_dim), dtype=jnp.float32))[0][:num_actions, :] * jnp.sqrt(0.5)
  if key_mode in (2, 3):
    key_action = jax.random.normal(keys[6], (num_actions, key_dim), dtype=jnp.float32)
    key_action = key_action / (jnp.linalg.norm(key_action, axis=-1, keepdims=True) + 1e-6)
  out = {
      "torso": init_mlp(keys[0], (obs_dim,) + tuple(torso)),
      # cuDNN-style fused GRU projections.  The recurrent candidate projection
      # is precomputed and then gated, allowing all three gates in two GEMMs.
      "gru_x": init_dense(keys[1], torso[-1], 3 * hidden),
      "gru_h": init_dense(keys[2], hidden, 3 * hidden),
      "heads": init_dense(keys[3], hidden, head_dim, scale=0.01),
      "heads_x": init_dense(keys[7], torso[-1], head_dim, scale=0.01),
      "z_mix": jax.random.normal(keys[4], (rank, num_actions, latent), dtype=jnp.float32) * 0.02,
      # Stable random observation/action key embedding for rule-side associative
      # memory.  These features are frozen during inner learning so credit keys do
      # not drift while the rule is trying to use them.
      "key_obs": key_obs,
      # Orthogonal action keys occupy half the key norm so same-state/different-
      # action and different-state/same-action collisions are balanced near 1/3
      # rather than saturating associative retrieval.
      "key_action": key_action,
      "key_version": jnp.asarray(float(key_mode), dtype=jnp.float32),
      "time_code": (jax.random.normal(keys[8], (time_bins, key_dim), dtype=jnp.float32) if key_mode in (2, 3) else jnp.zeros((1, key_dim), dtype=jnp.float32)),
      "key_gate": (jnp.ones((2,), dtype=jnp.float32) if key_mode == 3 else jnp.zeros((1,), dtype=jnp.float32)),
      "key_src": (jnp.ones((2,), dtype=jnp.float32) if key_src == "torso" else jnp.zeros((1,), dtype=jnp.float32)),
      "key_center": jnp.zeros((1 + (1 if key_center == 1 or key_center is True else 2 if key_center == 2 else 0),), dtype=jnp.float32),
  }
  if key_mode in (2, 3):
    out["time_code"] = out["time_code"] / (jnp.linalg.norm(out["time_code"], axis=-1, keepdims=True) + 1e-6)
  return out


def initial_state(batch_size: int, hidden: int = 96):
  return jnp.zeros((batch_size, hidden), dtype=jnp.float32)


def forward(params, state, obs, num_actions: int):
  latent = params["z_mix"].shape[-1]
  x = apply_mlp(obs, params["torso"])
  xp = dense(x, params["gru_x"])
  hp = dense(state, params["gru_h"])
  xz, xr, xn = jnp.split(xp, 3, axis=-1)
  hz, hr, hn = jnp.split(hp, 3, axis=-1)
  zgate = jax.nn.sigmoid(xz + hz)
  rgate = jax.nn.sigmoid(xr + hr)
  cand = jnp.tanh(xn + rgate * hn)
  h = (1.0 - zgate) * state + zgate * cand

  head = dense(h, params["heads"])
  if "heads_x" in params:
    head = head + dense(x, params["heads_x"])
  logits, y, z_base, z_low = jnp.split(
      head, [num_actions, num_actions + latent, num_actions + 2 * latent], axis=-1)
  z = z_base[:, None, :] + jnp.einsum("br,rap->bap", z_low, params["z_mix"])
  out = {"logits": logits, "y": y, "z": z}
  if "key_obs" in params:
    # JAX tracers cannot be converted to integers inside jitted callers; use the
    # static shape of time_code as the mode marker instead.  v2 always has >1 rows.
    if params.get("time_code", jnp.zeros((1, 1), dtype=jnp.float32)).shape[0] > 1:
      key_in = x if params.get("key_src", jnp.zeros((1,), dtype=jnp.float32)).shape[0] > 1 else obs
      kcmode = params.get("key_center", jnp.zeros((1,), dtype=jnp.float32)).shape[0]
      if kcmode == 2:
        key_in = key_in - jnp.mean(key_in, axis=-1, keepdims=True)
      elif kcmode == 3 and key_in.shape[0] > 1:
        key_in = key_in - jnp.mean(key_in, axis=0, keepdims=True)
      base_key = dense(key_in, params["key_obs"])
      base_key = base_key / (jnp.linalg.norm(base_key, axis=-1, keepdims=True) + 1e-3)
      phase = jnp.clip(obs[:, -1], 0.0, 1.0)
      tbins = params["time_code"].shape[0]
      tbin = jnp.floor(phase * (tbins - 1) + 0.5).astype(jnp.int32)
      time_key = jnp.asarray(params["time_code"])[tbin]
      state_time = base_key * time_key
      state_time = state_time / (jnp.linalg.norm(state_time, axis=-1, keepdims=True) + 1e-3)
      act_key = jnp.asarray(params["key_action"])
      if params.get("key_gate", jnp.zeros((1,), dtype=jnp.float32)).shape[0] > 1:
        exact = state_time[:, None, :] * act_key[None, :, :]
        exact = exact / (jnp.linalg.norm(exact, axis=-1, keepdims=True) + 1e-3)
        smooth = base_key[:, None, :] * act_key[None, :, :]
        smooth = smooth / (jnp.linalg.norm(smooth, axis=-1, keepdims=True) + 1e-3)
        key = jnp.concatenate([exact, smooth], axis=-1)
        state_key = state_time
      else:
        state_key = state_time
        key = state_key[:, None, :] * act_key[None, :, :]
        key = key / (jnp.linalg.norm(key, axis=-1, keepdims=True) + 1e-3)
    else:
      state_key = jnp.tanh(dense(obs, params["key_obs"]))
      if "key_version" in params:
        state_key = state_key / (jnp.linalg.norm(state_key, axis=-1, keepdims=True) + 1e-3)
      obs_key = jnp.repeat(state_key[:, None, :], num_actions, axis=1)
      act_key = jnp.repeat(params["key_action"][None, :, :], obs.shape[0], axis=0)
      key = jnp.concatenate([obs_key, act_key], axis=-1)
    out["state_key"] = state_key
    out["key"] = key
  return out, h


def unroll(params, state, observations, num_actions: int):
  def step(h, obs):
    out, new_h = forward(params, h, obs, num_actions)
    return new_h, out
  final_state, outs = jax.lax.scan(step, state, observations)
  return outs, final_state


def freeze_key_grads(grads):
  out = dict(grads)
  for name in ("key_obs", "key_action", "time_code"):
    if name in out:
      out[name] = jax.tree.map(jnp.zeros_like, out[name])
  return out
