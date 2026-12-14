"""Procedural continuous-control tasks with exact action-space regret.

The continuous analog of the procedural MDP families that made discrete
discovery work: tasks whose optimal action is exactly computable, so fitness
is exact regret rather than noisy reward.  Physics-free: throughput is orders
of magnitude higher than Brax, and variety is infinite.

Families (batched, auto-resetting, same interface as contenvs):
  "cbandit": continuous bandit -- reward = sum of gaussian bumps in action
             space at per-instance random locations; tests action-space value
             inference directly.  Observation is a random instance code.
  "ctrack":  state-dependent target tracking -- reward = -||a - f(s)||^2 where
             f is a per-instance random smooth function (random Fourier);
             state drifts with momentum; tests state-conditional continuous
             regression through memory.
  "cmemory": like ctrack but f depends on a latent variable only observable
             through a delayed/noisy channel -- memory-dependent continuous
             control (the continuous analog of MemoryChain).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def make_procedural(kind: str, batch: int, horizon: int = 20, act_dim: int = 4,
                    obs_dim: int = 12, seed: int = 0, nbump: int = 3, latent_dim: int = 4):
  rng = jax.random.PRNGKey(seed)
  keys = jax.random.split(rng, 6)

  if kind == "cbanditd":
    # dense continuous bandit: reward = 1 - ||a - c||^2/act_dim for per-instance
    # random target point c.  Informative everywhere; the minimal test of
    # continuous action-space inference through memory.
    centers = jax.random.uniform(keys[0], (batch, 1, act_dim), minval=-0.7, maxval=0.7)
    codes = jax.random.normal(keys[2], (batch, obs_dim))

    def reset(rng):
      phase = jnp.zeros((batch,), dtype=jnp.float32)
      obs = jnp.concatenate([codes, phase[:, None]], axis=-1)
      return (phase,), obs

    def step(rng, carry, action):
      (phase,) = carry
      d2 = jnp.sum((action - centers[:, 0, :]) ** 2, axis=-1)
      rew = 1.0 - d2 / act_dim
      new_phase = jnp.mod(phase + 1.0 / horizon, 1.0)
      obs = jnp.concatenate([codes, new_phase[:, None]], axis=-1)
      return (new_phase,), obs, rew, jnp.zeros((batch,), dtype=jnp.float32)

    opt_reward = jnp.ones((batch,), dtype=jnp.float32)
    return {"kind": kind, "batch_size": batch, "act_dim": act_dim, "obs_dim": obs_dim + 1,
            "horizon": horizon, "reset": reset, "step": step, "continuous": True,
            "opt_reward": opt_reward, "name": f"cbanditd-{seed}", "centers": centers}

  if kind == "cbandit":
    # per-instance random bump centers in action space + instance code observation
    centers = jax.random.uniform(keys[0], (batch, nbump, act_dim), minval=-0.8, maxval=0.8)
    heights = jax.random.uniform(keys[1], (batch, nbump), minval=0.3, maxval=1.0)
    widths = jnp.full((batch, nbump), 0.15)
    codes = jax.random.normal(keys[2], (batch, obs_dim))  # uninformative obs
    best_val = jnp.max(heights, axis=-1)  # per-instance optimal reward

    def reset(rng):
      phase = jnp.zeros((batch,), dtype=jnp.float32)
      obs = jnp.concatenate([codes, phase[:, None]], axis=-1)
      return (phase,), obs

    def step(rng, carry, action):
      (phase,) = carry
      d2 = jnp.sum((action[:, None, :] - centers) ** 2, axis=-1)  # (B,nbump)
      rew = jnp.sum(heights * jnp.exp(-d2 / (2 * widths ** 2)), axis=-1)
      new_phase = jnp.mod(phase + 1.0 / horizon, 1.0)
      obs = jnp.concatenate([codes, new_phase[:, None]], axis=-1)
      return (new_phase,), obs, rew, jnp.zeros((batch,), dtype=jnp.float32)

    def regret_weight(params=None):
      return best_val
    meta = {"kind": kind, "batch_size": batch, "act_dim": act_dim, "obs_dim": obs_dim + 1,
            "horizon": horizon, "reset": reset, "step": step, "continuous": True,
            "opt_reward": best_val, "name": f"cbandit-{seed}"}
    return meta

  # ctrack / cmemory: random smooth state-dependent target function
  nf = 8
  freq = jax.random.normal(keys[0], (batch, nf, obs_dim)) * 1.5
  phase_rf = jax.random.uniform(keys[1], (batch, nf), minval=0, maxval=2 * jnp.pi)
  amp = jax.random.uniform(keys[2], (batch, nf, act_dim), minval=-1.0, maxval=1.0) / jnp.sqrt(nf)
  state0 = jax.random.normal(keys[3], (batch, obs_dim)) * 0.3
  latents = jax.random.uniform(keys[4], (batch, latent_dim), minval=-1.0, maxval=1.0)
  # latent enters target function for cmemory
  lfreq = jax.random.normal(keys[5], (batch, nf, latent_dim)) * 1.5

  def target_fn(state, lat):
    proj = jnp.einsum("bo,bfo->bf", state, freq)  # (B,nf)
    if lat is not None:
      proj = proj + jnp.einsum("bl,bfl->bf", lat, lfreq)
    return jnp.clip(jnp.einsum("bf,bfa->ba", jnp.sin(proj + phase_rf), amp), -1.0, 1.0)

  use_latent = (kind == "cmemory")
  # observation channel: state + noisy sparse latent readout (cmemory) or state only
  def make_obs(state, lat, phase):
    if use_latent:
      # latent observable only in first 25% of the phase clock: memory required later
      gate = (phase < 0.25).astype(jnp.float32)[:, None]
      lat_obs = lat * gate
    else:
      lat_obs = lat
    return jnp.concatenate([state, lat_obs, phase[:, None]], axis=-1)

  full_obs_dim = obs_dim + latent_dim + 1

  def reset(rng):
    phase = jnp.zeros((batch,), dtype=jnp.float32)
    noise = jax.random.normal(rng, state0.shape) * 0.1
    st = state0 + noise
    obs = make_obs(st, latents, phase)
    return (st, phase), obs

  def step(rng, carry, action):
    st, phase = carry
    tgt = target_fn(st, latents if use_latent else None)
    d2 = jnp.sum((action - tgt) ** 2, axis=-1)
    rew = 1.0 - d2 / act_dim  # in [-1, 1]-ish; 1.0 = perfect tracking
    # state dynamics: slow drift + small action-independent noise
    rng, kn = jax.random.split(rng)
    st = st + 0.05 * jax.random.normal(kn, st.shape)
    st = jnp.clip(st, -2.0, 2.0)
    new_phase = jnp.mod(phase + 1.0 / horizon, 1.0)
    obs = make_obs(st, latents, new_phase)
    return (st, new_phase), obs, rew, jnp.zeros((batch,), dtype=jnp.float32)

  # exact optimal reward baseline: perfect tracking => 1.0 per step
  opt_reward = jnp.ones((batch,), dtype=jnp.float32)
  return {"kind": kind, "batch_size": batch, "act_dim": act_dim, "obs_dim": full_obs_dim,
          "horizon": horizon, "reset": reset, "step": step, "continuous": True,
          "opt_reward": opt_reward, "name": f"{kind}-{seed}",
          "target_fn": target_fn, "latents": latents, "use_latent": use_latent}


def make_env(name: str, batch: int, horizon: int = 20, act_dim: int = 4, seed: int = 0):
  """Factory mirroring contenvs.make_env for procedural kinds: 'cbandit', 'ctrack', 'cmemory'."""
  base = name.split("#")[0]
  if base in ("cbandit", "cbanditd"):
    return make_procedural(base, batch, horizon, act_dim=act_dim, obs_dim=12, seed=seed)
  if base in ("ctrack", "cmemory"):
    return make_procedural(base, batch, horizon, act_dim=act_dim, obs_dim=12, seed=seed)
  raise ValueError(f"unknown procedural continuous env {name}")
