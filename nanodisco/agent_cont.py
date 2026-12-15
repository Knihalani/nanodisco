"""Continuous-action probe agent.

The discrete NanoDisco agent enumerated actions; the continuous agent instead
maintains P learned probe actions -- points in the continuous action space whose
positions are meta-learned and state-refined.  The policy itself is a Gaussian
(mu, log_std) over the raw action space.

Key identities:
  * "logits" are probe-affinity logits implied by the policy:
        logit_i = -||mu - probe_i||^2 / (2 * mean_var)
    so softmax(logits) is the Gibbs distribution over probes induced by the
    Gaussian policy.  Training categorical_kl(pi_target, logits) therefore
    shapes the continuous policy mean/std directly, with the exact same loss
    form as the discrete system.
  * probe keys are formed exactly as discrete action keys were:
    key(s, probe) = norm(state_key * act_enc(probe_vector)).  Taken continuous
    actions are encoded with the same act_enc, so memory writes land in the
    same key space the probes query -- a continuous-action associative memory.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .core import init_dense, dense, apply_mlp, init_mlp
from . import agent as _dagent


def init_params(rng, obs_dim: int, act_dim: int, num_probes: int = 32, hidden: int = 96,
                latent: int = 16, rank: int = 8, torso=(128,), key_dim: int | None = None,
                time_bins: int = 128):
  keys = jax.random.split(rng, 12)
  if key_dim is None:
    key_dim = latent
  head_dim = 2 * act_dim + 2 * latent + rank  # mu, log_std, y(latent), z_base, z_low
  key_obs = init_dense(keys[5], obs_dim, key_dim)
  key_obs = {"w": key_obs["w"].at[-1].set(0.0), "b": key_obs["b"]}  # phase out of state key
  time_code = jax.random.normal(keys[8], (time_bins, key_dim), dtype=jnp.float32)
  time_code = time_code / (jnp.linalg.norm(time_code, axis=-1, keepdims=True) + 1e-6)
  base_probes = jax.random.uniform(keys[10], (num_probes, act_dim), dtype=jnp.float32,
                                   minval=-1.0, maxval=1.0)
  return {
      "torso": init_mlp(keys[0], (obs_dim,) + tuple(torso)),
      "gru_x": init_dense(keys[1], torso[-1], 3 * hidden),
      "gru_h": init_dense(keys[2], hidden, 3 * hidden),
      "heads": init_dense(keys[3], hidden, head_dim, scale=0.01),
      "heads_x": init_dense(keys[7], torso[-1], head_dim, scale=0.01),
      "z_mix": jax.random.normal(keys[4], (rank, num_probes, latent), dtype=jnp.float32) * 0.02,
      "key_obs": key_obs,
      # continuous action encoder: action vector -> key_dim direction
      "act_enc": init_dense(keys[6], act_dim, key_dim, scale=1.0),
      "time_code": time_code,
      # probe geometry: fixed base positions + state-conditioned refinement
      "base_probes": base_probes,
      "probe_delta": init_dense(keys[9], hidden, num_probes * act_dim, scale=0.01),
      "probe_scale": jnp.zeros((1,), dtype=jnp.float32),  # tanh-scaled refinement magnitude
      "log_std_init": jnp.full((act_dim,), -1.0, dtype=jnp.float32),
      "key_version": jnp.asarray(2.0, dtype=jnp.float32),
  }


def initial_state(batch_size: int, hidden: int = 96):
  return jnp.zeros((batch_size, hidden), dtype=jnp.float32)


def encode_action(params, a):
  """Continuous action vector(s) -> unit key direction.  a: (..., act_dim)."""
  k = jnp.einsum("...i,io->...o", a, params["act_enc"]["w"]) + params["act_enc"]["b"]
  # act_key_scale: meta-learned weight of the action half of memory keys relative
  # to the state half -- the state-vs-action selectivity balance of retrieval.
  return params.get("act_key_scale", 1.0) * k / (jnp.linalg.norm(k, axis=-1, keepdims=True) + 1e-3)


def _clip_obs(obs):
  return obs / (1.0 + jnp.abs(obs))  # soft-clip: bounded inputs, unsaturated torso


def cell(params, state, obs):
  """Sequential part of forward (identical GRU math to the discrete agent)."""
  return _dagent.cell(params, state, _clip_obs(obs))


def _split_head(params, x, h, act_dim: int):
  latent = params["z_mix"].shape[-1]
  head = dense(h, params["heads"])
  if "heads_x" in params:
    head = head + dense(x, params["heads_x"])
  mu, log_std, y, z_base, z_low = jnp.split(
      head, [act_dim, 2 * act_dim, 2 * act_dim + latent, 2 * act_dim + 2 * latent], axis=-1)
  mu = jnp.tanh(mu)  # actions in [-1,1]
  log_std = jnp.clip(log_std + params["log_std_init"], -4.0, 1.0)
  return mu, log_std, y, z_base, z_low


def policy(params, x, h, act_dim: int):
  """Only what action sampling needs: Gaussian mean and log-std."""
  mu, log_std, _, _, _ = _split_head(params, x, h, act_dim)
  return {"mu": mu, "log_std": log_std}


def heads(params, x, h, obs, act_dim: int, with_keys: bool = True):
  """Non-recurrent part of forward; any leading batch shape (e.g. a whole (T,B) rollout)."""
  num_probes = params["z_mix"].shape[1]
  mu, log_std, y, z_base, z_low = _split_head(params, x, h, act_dim)
  z = z_base[..., None, :] + jnp.einsum("...r,rap->...ap", z_low, params["z_mix"])

  # probes centered on the policy mean (detached): meta-learned offsets in a
  # shell around current behavior rather than fixed points in action space
  pdelta = dense(h, params["probe_delta"]).reshape(h.shape[:-1] + (num_probes, act_dim))
  scale = jax.nn.sigmoid(params["probe_scale"][0]) * 0.5
  mu_anchor = jax.lax.stop_gradient(mu)[..., None, :]
  probes = jnp.clip(mu_anchor + scale * (params["base_probes"] * 0.3 + jnp.tanh(pdelta)), -1.0, 1.0)

  # probe-affinity logits induced by the Gaussian policy
  mean_var = jnp.mean(jnp.exp(2.0 * log_std), axis=-1, keepdims=True) + 1e-4
  d2 = jnp.sum((mu[..., None, :] - probes) ** 2, axis=-1)  # (...,P)
  logits = -d2 / (2.0 * mean_var)
  out = {"logits": logits, "y": y, "z": z, "mu": mu, "log_std": log_std, "probes": probes}
  if with_keys:
    out.update(keys(params, obs, probes, act_dim))
  return out


def keys(params, obs, probes, act_dim: int):
  """Memory keys: state-time key x encoded probe action (frozen features)."""
  num_probes = params["z_mix"].shape[1]
  key_in = _clip_obs(obs)
  base_key = dense(key_in, params["key_obs"])
  base_key = base_key / (jnp.linalg.norm(base_key, axis=-1, keepdims=True) + 1e-3)
  phase = jnp.clip(obs[..., -1], 0.0, 1.0)
  tbins = params["time_code"].shape[0]
  tbin = jnp.floor(phase * (tbins - 1) + 0.5).astype(jnp.int32)
  time_key = jnp.asarray(params["time_code"])[tbin]
  state_key = base_key * time_key
  state_key = state_key / (jnp.linalg.norm(state_key, axis=-1, keepdims=True) + 1e-3)
  act_key = encode_action(params, probes)
  st = state_key / (jnp.linalg.norm(state_key, axis=-1, keepdims=True) + 1e-3)
  st_rep = jnp.repeat(st[..., None, :], num_probes, axis=-2)
  key = jnp.concatenate([st_rep, act_key], axis=-1)  # (...,P,2*key_dim)
  # key_state/key_act: the two halves of `key` (state part shared by all probes),
  # so consumers can apply a linear map to each half instead of the (...,P,2K) concat.
  return {"key": key, "state_key": state_key, "base_key": base_key, "key_state": st, "key_act": act_key}


def forward(params, state, obs, act_dim: int):
  x, h = cell(params, state, obs)
  return heads(params, x, h, obs, act_dim), h


def replay(params, obs, h0, reset, act_dim: int, hint=None, with_keys: bool = False):
  """Batched replay over a stored rollout; only the GRU recurrence is sequential."""
  x = apply_mlp(_clip_obs(obs), params["torso"])
  xp = dense(x, params["gru_x"])
  H = _dagent.gru_scan(params["gru_h"], xp, h0, reset, hint)
  return heads(params, x, H, obs, act_dim, with_keys=with_keys)


def encode_taken_key(params, state_key, base_key, a):
  """Full concatenated memory key for an executed continuous action."""
  ak = encode_action(params, a)
  st = state_key / (jnp.linalg.norm(state_key, axis=-1, keepdims=True) + 1e-3)
  return jnp.concatenate([st, ak], axis=-1)

def sample_action(params, out, rng):
  eps = jax.random.normal(rng, out["mu"].shape, dtype=jnp.float32)
  a = out["mu"] + jnp.exp(out["log_std"]) * eps
  return jnp.clip(a, -1.0, 1.0)


def unroll(params, state, observations, act_dim: int):
  def step(h, obs):
    out, new_h = forward(params, h, obs, act_dim)
    return new_h, out
  final_state, outs = jax.lax.scan(step, state, observations)
  return outs, final_state
