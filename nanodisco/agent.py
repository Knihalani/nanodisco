"""Compact recurrent actor with factorized action-conditional predictions."""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp

from .core import init_dense, dense, apply_mlp, init_mlp


_INIT_STATIC = ("obs_dim", "num_actions", "hidden", "latent", "rank", "torso", "key_dim", "key_mode",
                "time_bins", "key_src", "key_center", "_raw")


def init_params(rng, obs_dim: int, num_actions: int, hidden: int = 96, latent: int = 16,
                rank: int = 8, torso=(128,), key_dim: int | None = None, key_mode: int = 1,
                time_bins: int = 128, key_src: str = "obs", key_center: bool = False):
  """Fresh agent parameters.

  Called eagerly (concrete rng), the random draws run as ONE jitted program per
  config instead of ~20 separately compiled eager ops (each jax.random.normal
  shape is its own small compile, ~0.4 s, too short for the persistent compile
  cache); only the key_action / time_code normalisations stay eager, because
  XLA fuses those reductions differently inside a jit (1 ulp).  Bitwise
  identical to the all-eager construction.  Under tracing (vmap/jit callers)
  the original op-by-op construction is traced unchanged."""
  kw = dict(obs_dim=obs_dim, num_actions=num_actions, hidden=hidden, latent=latent, rank=rank,
            torso=tuple(torso), key_dim=key_dim, key_mode=key_mode, time_bins=time_bins, key_src=key_src,
            key_center=key_center)
  if isinstance(rng, jax.core.Tracer) or os.environ.get("ND_INIT_JIT", "1") == "0":
    return _init_params_impl(rng, **kw)
  try:
    hash(tuple(kw.values()))
  except TypeError:
    return _init_params_impl(rng, **kw)
  out = _init_params_jit(rng, **kw, _raw=True)
  return _finish_keys(out, key_mode, num_actions)


def _finish_keys(out, key_mode, num_actions):
  out = dict(out)
  if key_mode in (2, 3):
    ka = out["key_action"]
    out["key_action"] = ka / (jnp.linalg.norm(ka, axis=-1, keepdims=True) + 1e-6)
    out["time_code"] = out["time_code"] / (jnp.linalg.norm(out["time_code"], axis=-1, keepdims=True) + 1e-6)
  else:
    out["key_action"] = jnp.linalg.qr(out["key_action"])[0][:num_actions, :] * jnp.sqrt(0.5)
  return out


def _init_params_impl(rng, obs_dim: int, num_actions: int, hidden: int = 96, latent: int = 16,
                      rank: int = 8, torso=(128,), key_dim: int | None = None, key_mode: int = 1,
                      time_bins: int = 128, key_src: str = "obs", key_center: bool = False, _raw: bool = False):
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
  if _raw:  # draws only; init_params finishes the normalisations eagerly (_finish_keys)
    key_action = (jax.random.normal(keys[6], (num_actions, key_dim), dtype=jnp.float32) if key_mode in (2, 3)
                  else jax.random.normal(keys[6], (key_dim, key_dim), dtype=jnp.float32))
  else:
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
  if key_mode in (2, 3) and not _raw:
    out["time_code"] = out["time_code"] / (jnp.linalg.norm(out["time_code"], axis=-1, keepdims=True) + 1e-6)
  return out


_init_params_jit = jax.jit(_init_params_impl, static_argnames=_INIT_STATIC)


def initial_state(batch_size: int, hidden: int = 96):
  return jnp.zeros((batch_size, hidden), dtype=jnp.float32)


def gru_gates(params, x, state):
  """GRU pre-activations: (xp, hp) with xp = x @ Wx + bx, hp = state @ Wh + bh."""
  return dense(x, params["gru_x"]), dense(state, params["gru_h"])


def gru_from_pre(xp, hp, state):
  """Elementwise GRU update given input/recurrent pre-activations."""
  xz, xr, xn = jnp.split(xp, 3, axis=-1)
  hz, hr, hn = jnp.split(hp, 3, axis=-1)
  zgate = jax.nn.sigmoid(xz + hz)
  rgate = jax.nn.sigmoid(xr + hr)
  cand = jnp.tanh(xn + rgate * hn)
  return (1.0 - zgate) * state + zgate * cand


def cell(params, state, obs):
  """Sequential part of forward: torso features x and the new recurrent state."""
  x = apply_mlp(obs, params["torso"])
  xp, hp = gru_gates(params, x, state)
  return x, gru_from_pre(xp, hp, state)


def cell_zero_state(params, obs):
  """cell(params, zeros, obs) without the recurrent (N,H)x(H,3H) GEMM.

  Every row of 0 @ Wh is the same (3H,) vector sum_i 0*Wh[i, :]: +-0 where the
  column of Wh is finite, NaN where it holds a NaN/inf.  It is computed once on
  Wh itself (an (H,3H) elementwise op, no GEMM) and added to bh, so the result
  matches cell() for non-finite Wh too (NaN propagates exactly as in the GEMM);
  for finite Wh it is bh + 0 == bh."""
  x = apply_mlp(obs, params["torso"])
  xp = dense(x, params["gru_x"])
  wh, bh = params["gru_h"]["w"], params["gru_h"]["b"]
  hp = jnp.broadcast_to(bh + jnp.sum(wh * jnp.zeros((), wh.dtype), axis=-2), xp.shape)
  return x, gru_from_pre(xp, hp, jnp.zeros(xp.shape[:-1] + (hp.shape[-1] // 3,), xp.dtype))


def policy_logits(params, x, h, num_actions: int):
  """Only the policy logits (what action sampling needs); same ops as heads()."""
  head = dense(h, params["heads"])
  if "heads_x" in params:
    head = head + dense(x, params["heads_x"])
  return head[..., :num_actions]


def heads(params, x, h, obs, num_actions: int, with_keys: bool = True):
  """Non-recurrent part of forward.  Works on any leading batch shape, so a whole
  rollout (T,B) can be evaluated in one batched call after the sequential scan."""
  latent = params["z_mix"].shape[-1]
  head = dense(h, params["heads"])
  if "heads_x" in params:
    head = head + dense(x, params["heads_x"])
  logits, y, z_base, z_low = jnp.split(
      head, [num_actions, num_actions + latent, num_actions + 2 * latent], axis=-1)
  z = z_base[..., None, :] + jnp.einsum("...r,rap->...ap", z_low, params["z_mix"])
  out = {"logits": logits, "y": y, "z": z}
  if with_keys and "key_obs" in params:
    out.update(keys(params, x, obs, num_actions))
  return out


def keys(params, x, obs, num_actions: int):
  """Rule-side memory keys (frozen features; never receive inner gradients)."""
  # JAX tracers cannot be converted to integers inside jitted callers; use the
  # static shape of time_code as the mode marker instead.  v2 always has >1 rows.
  if params.get("time_code", jnp.zeros((1, 1), dtype=jnp.float32)).shape[0] > 1:
    key_in = x if params.get("key_src", jnp.zeros((1,), dtype=jnp.float32)).shape[0] > 1 else obs
    kcmode = params.get("key_center", jnp.zeros((1,), dtype=jnp.float32)).shape[0]
    if kcmode == 2:
      key_in = key_in - jnp.mean(key_in, axis=-1, keepdims=True)
    elif kcmode == 3 and key_in.shape[-2] > 1:
      # batch-axis centering is per time step (axis -2 is the env batch axis)
      key_in = key_in - jnp.mean(key_in, axis=-2, keepdims=True)
    base_key = dense(key_in, params["key_obs"])
    base_key = base_key / (jnp.linalg.norm(base_key, axis=-1, keepdims=True) + 1e-3)
    phase = jnp.clip(obs[..., -1], 0.0, 1.0)
    tbins = params["time_code"].shape[0]
    tbin = jnp.floor(phase * (tbins - 1) + 0.5).astype(jnp.int32)
    time_key = jnp.asarray(params["time_code"])[tbin]
    state_time = base_key * time_key
    state_time = state_time / (jnp.linalg.norm(state_time, axis=-1, keepdims=True) + 1e-3)
    act_key = jnp.asarray(params["key_action"])
    if params.get("key_gate", jnp.zeros((1,), dtype=jnp.float32)).shape[0] > 1:
      exact = state_time[..., None, :] * act_key
      exact = exact / (jnp.linalg.norm(exact, axis=-1, keepdims=True) + 1e-3)
      smooth = base_key[..., None, :] * act_key
      smooth = smooth / (jnp.linalg.norm(smooth, axis=-1, keepdims=True) + 1e-3)
      key = jnp.concatenate([exact, smooth], axis=-1)
      state_key = state_time
    else:
      state_key = state_time
      key = state_key[..., None, :] * act_key
      key = key / (jnp.linalg.norm(key, axis=-1, keepdims=True) + 1e-3)
  else:
    state_key = jnp.tanh(dense(obs, params["key_obs"]))
    if "key_version" in params:
      state_key = state_key / (jnp.linalg.norm(state_key, axis=-1, keepdims=True) + 1e-3)
    obs_key = jnp.repeat(state_key[..., None, :], num_actions, axis=-2)
    act_key = jnp.broadcast_to(params["key_action"], obs_key.shape[:-2] + params["key_action"].shape)
    key = jnp.concatenate([obs_key, act_key], axis=-1)
  return {"state_key": state_key, "key": key}


def forward(params, state, obs, num_actions: int):
  x, h = cell(params, state, obs)
  return heads(params, x, h, obs, num_actions), h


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


# ---------------------------------------------------------------------------
# Sequence-level GRU with a launch-minimal custom VJP.
#
# Autodiff of a scan whose body is the whole agent forward puts *everything*
# (torso, heads, keys, and per-step weight-gradient accumulation dW += x^T dy)
# inside the sequential reverse loop: ~50 kernels per time step.  Only the
# recurrence h_{t-1} -> h_t is genuinely sequential.  gru_scan isolates it:
#   forward : one recurrent GEMM + one elementwise fusion per step (or none at
#             all when the caller already holds the exact hidden states, `hint`)
#   backward: one elementwise VJP fusion + one GEMM (dhp @ Wh^T) per step; the
#             recurrent pre-activations and all weight gradients are computed as
#             single (T*B)-row GEMMs outside the loop.
# Same chain rule as autodiff; only the summation order of dWh/dbh changes.
# ---------------------------------------------------------------------------

# Unroll factor of the reverse GRU recurrence in the custom VJP.  Bitwise-identical; T4 proxy
# -85 kernels/step discrete and -169 continuous at 4, but ~5-10% slower on CPU (continuous),
# so off by default: enable for a GPU A/B with ND_GRU_BWD_UNROLL=4.
GRU_BWD_UNROLL = int(os.environ.get("ND_GRU_BWD_UNROLL", "1"))
# Same for the forward recurrence (replay): a GPU A/B knob; the default 1 keeps the loop as is.
GRU_FWD_UNROLL = int(os.environ.get("ND_GRU_FWD_UNROLL", "1"))


def _h_in(h0, H, rmask):
  prev = jnp.where(rmask[:-1, :, None] > 0, jnp.zeros_like(H[:-1]), H[:-1])
  return jnp.concatenate([h0[None], prev], axis=0)


def _gru_scan_impl(wh, bh, xp, h0, rmask):
  def body(h, inp):
    xp_t, r_t = inp
    hp = jnp.einsum("...i,io->...o", h, wh) + bh
    h_new = gru_from_pre(xp_t, hp, h)
    return jnp.where(r_t[:, None] > 0, jnp.zeros_like(h_new), h_new), h_new
  _, H = jax.lax.scan(body, h0, (xp, rmask), unroll=GRU_FWD_UNROLL)
  return H


def _gru_scan_bwd_core(wh, bh, xp, h0, rmask, H, gH):
  H_in = _h_in(h0, H, rmask)
  HP = jnp.einsum("tbi,io->tbo", H_in, wh) + bh  # batched recurrent pre-activations
  # All gate-local derivative factors are elementwise in (xp, hp, h_in): compute
  # them for every step at once.  With a = dL/dh_out (total), the GRU VJP is
  #   d(z_pre)=a*cz, d(r_pre)=a*cr, d(n_pre)=a*cn, dh_in = a*(1-z) + dhp @ Wh^T,
  # dhp = d(pre) * [1, 1, r], dxp = d(pre).
  xz, xr, xn = jnp.split(xp, 3, axis=-1)
  hz, hr, hn = jnp.split(HP, 3, axis=-1)
  z = jax.nn.sigmoid(xz + hz)
  r = jax.nn.sigmoid(xr + hr)
  n = jnp.tanh(xn + r * hn)
  cz = (n - H_in) * (z * (1.0 - z))
  cn = z * (1.0 - n * n)
  cr = cn * hn * (r * (1.0 - r))
  C = jnp.concatenate([cz, cr, cn], axis=-1)            # d(pre)/da
  D = jnp.concatenate([cz, cr, cn * r], axis=-1)        # d(hp)/da
  U = 1.0 - z

  def body(carry, inp):
    g_t, d_t, u_t, r_t = inp
    a = g_t + jnp.where(r_t[:, None] > 0, jnp.zeros_like(carry), carry)
    dhp = (a[:, None, :] * d_t).reshape(a.shape[0], -1)
    return a * u_t + jnp.einsum("bo,io->bi", dhp, wh), a

  D3 = D.reshape(D.shape[:-1] + (3, D.shape[-1] // 3))
  dh0, A = jax.lax.scan(body, jnp.zeros_like(h0), (gH, D3, U, rmask), reverse=True,
                        unroll=GRU_BWD_UNROLL)
  # [A,A,A] * C / D as broadcast multiplies over (T,B,3,H) views (no (T,B,3H) concat buffer)
  A4 = A[..., None, :]
  dXP = (A4 * C.reshape(D3.shape)).reshape(C.shape)
  dHP = (A4 * D3).reshape(D.shape)
  dwh = jnp.einsum("tbi,tbo->io", H_in, dHP)
  dbh = jnp.sum(dHP, axis=(0, 1))
  return dwh, dbh, dXP, dh0


@jax.custom_vjp
def _gru_scan(wh, bh, xp, h0, rmask):
  return _gru_scan_impl(wh, bh, xp, h0, rmask)


def _gru_scan_fwd(wh, bh, xp, h0, rmask):
  H = _gru_scan_impl(wh, bh, xp, h0, rmask)
  return H, (wh, bh, xp, h0, rmask, H)


def _gru_scan_bwd(res, gH):
  wh, bh, xp, h0, rmask, H = res
  dwh, dbh, dXP, dh0 = _gru_scan_bwd_core(wh, bh, xp, h0, rmask, H, gH)
  return dwh, dbh, dXP, dh0, jnp.zeros_like(rmask)


_gru_scan.defvjp(_gru_scan_fwd, _gru_scan_bwd)


@jax.custom_vjp
def _gru_scan_hint(wh, bh, xp, h0, rmask, hint):
  return hint


def _gru_scan_hint_fwd(wh, bh, xp, h0, rmask, hint):
  return hint, (wh, bh, xp, h0, rmask, hint)


def _gru_scan_hint_bwd(res, gH):
  wh, bh, xp, h0, rmask, H = res
  dwh, dbh, dXP, dh0 = _gru_scan_bwd_core(wh, bh, xp, h0, rmask, H, gH)
  return dwh, dbh, dXP, dh0, jnp.zeros_like(rmask), jnp.zeros_like(H)


_gru_scan_hint.defvjp(_gru_scan_hint_fwd, _gru_scan_hint_bwd)


def gru_scan(gru_h, xp, h0, reset, hint=None):
  """Hidden states H[t] (pre-reset) of the GRU over a sequence.

  xp: (T,B,3H) input pre-activations (x @ Wx + bx), h0: (B,H), reset: (T,B)
  (state is zeroed after step t where reset[t]).  `hint`: the exact H the caller
  already computed with the same parameters (e.g. during the rollout); it is
  returned as the primal and only the backward pass is evaluated.
  """
  rmask = reset.astype(jnp.bool_).astype(jnp.float32)
  if hint is None:
    return _gru_scan(gru_h["w"], gru_h["b"], xp, h0, rmask)
  return _gru_scan_hint(gru_h["w"], gru_h["b"], xp, h0, rmask, hint)


def replay(params, obs, h0, reset, num_actions: int, hint=None, with_keys: bool = False):
  """Batched replay of forward over a stored rollout: returns (outs, X, H)."""
  x = apply_mlp(obs, params["torso"])
  xp = dense(x, params["gru_x"])
  H = gru_scan(params["gru_h"], xp, h0, reset, hint)
  return heads(params, x, H, obs, num_actions, with_keys=with_keys), x, H
