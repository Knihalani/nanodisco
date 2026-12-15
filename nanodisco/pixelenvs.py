"""Jittable pixel/structured environment adapters (gymnax MinAtar, bsuite).

Unified interface matching mdps/catch: batched auto-resetting streams with a
rollout-phase clock channel appended to flattened observations, so the same
rule memory keying distribution applies as in training. gymnax >=1.x envs
auto-reset internally; terminal = terminated | truncated (natural episode ends
only — the phase clock cycles independently and does not force termination).
"""

from __future__ import annotations

import copy

import jax
import jax.numpy as jnp
import gymnax


# Large per-env data tables (gymnax MNISTBandit holds ~47 MB of images as object
# attributes).  Closed over, they become HLO constants that bloat compilation;
# make_env exposes them as env["tables"] so jitted programs can take them as
# ARGUMENTS and rebuild reset/step with env["bind"](tables) inside the trace.
_TABLE_ATTRS = ("images", "labels")


def make_env(name: str, batch: int, horizon: int = 20, reset_cond: bool = False,
             reset_axes: tuple = (), _gymnax_env=None):
  """Batched auto-resetting env adapter.

  reset_cond: perform gymnax's auto-reset with a batch-level
    lax.cond(any(done)) instead of computing reset_env for every lane every step
    (bitwise identical: same key split, same select).  reset_axes names vmap
    axes (vmap(..., axis_name=...)) the caller maps this env over; the predicate
    is reduced across them so the cond stays a real branch under vmap.
  """
  if _gymnax_env is None:
    try:
      env, params = gymnax.make(name)
    except Exception as ex:
      # Loud, attributable failure (e.g. Seaquest-MinAtar / FrozenLake-misc are not
      # registered in gymnax 0.0.9): callers must record an error row, not drop the env.
      raise ValueError(f"env {name!r} unavailable in installed gymnax ({type(ex).__name__}: {ex})") from ex
  else:
    env, params = _gymnax_env
  obs0, state0 = env.reset(jax.random.PRNGKey(0), params)
  flat_dim = int(obs0.size)
  num_actions = int(env.num_actions)
  tables = {a: getattr(env, a) for a in _TABLE_ATTRS if hasattr(env, a) and hasattr(getattr(env, a), "shape")}

  def augment(obs, phase):
    flat = obs.reshape((batch, -1)).astype(jnp.float32)
    return jnp.concatenate([flat, phase[:, None]], axis=-1)

  def build(e):
    def reset(rng):
      keys = jax.random.split(rng, batch)
      obs, state = jax.vmap(lambda k: e.reset(k, params))(keys)
      phase = jnp.zeros((batch,), dtype=jnp.float32)
      return (state, phase), augment(obs, phase)

    def gym_step(keys, state, action):
      if not reset_cond:
        return jax.vmap(lambda k, s, a: e.step(k, s, a, params))(keys, state, action)
      # == gymnax Environment.step, with the reset gated on any lane terminating.
      ks = jax.vmap(jax.random.split)(keys)
      key_step, key_reset = ks[:, 0], ks[:, 1]
      obs_st, state_st, reward, done, info = jax.vmap(
          lambda k, s, a: e.step_env(k, s, a, params))(key_step, state, action)
      pred = jnp.any(done)
      if reset_axes:
        pred = jax.lax.psum(pred.astype(jnp.int32), reset_axes) > 0

      def do_reset(_):
        obs_re, state_re = jax.vmap(lambda k: e.reset_env(k, params))(key_reset)
        sel = lambda x, y: jax.vmap(jax.lax.select)(done, x, y)
        return jax.tree.map(sel, state_re, state_st), sel(obs_re, obs_st)

      state_o, obs_o = jax.lax.cond(pred, do_reset, lambda _: (state_st, obs_st), None)
      return obs_o, state_o, reward, done, info

    def step(rng, carry, action):
      state, phase = carry
      keys = jax.random.split(rng, batch)
      step_out = gym_step(keys, state, action)
      if len(step_out) == 6:
        obs, new_state, reward, terminated, truncated, info = step_out
        done = terminated | truncated
      else:
        obs, new_state, reward, done, info = step_out
      new_phase = jnp.mod(phase + 1.0 / horizon, 1.0)
      new_phase = jnp.where(done, jnp.zeros_like(phase), new_phase)
      return (new_state, new_phase), augment(obs, new_phase), reward.astype(jnp.float32), done
    return reset, step

  def bind(new_tables):
    """(reset, step) reading data tables from `new_tables` (e.g. jit arguments)."""
    if not tables:
      return build(env)
    e = copy.copy(env)
    for a, v in new_tables.items():
      setattr(e, a, v)
    return build(e)

  reset, step = build(env)
  return {
      "name": name,
      "batch_size": batch,
      "num_actions": num_actions,
      "obs_dim": flat_dim + 1,
      "horizon": horizon,
      "reset": reset,
      "step": step,
      "tables": tables,
      "bind": bind,
      "gymnax": (env, params),
  }


def make_probe_eval(env, hidden, num_actions, chunk_steps=400, greedy=True, eval_seed=999):
  """Returns validation_fn(p) -> mean episode return over chunk, episodes counted on completion.

  eval_seed: PRNG seed of the evaluation stream (reset key = eval_seed, step keys
  from eval_seed + 1).  Default 999 is the legacy fixed key, identical for every
  training seed; pass a per-seed value for fresh eval keys (opt-in)."""
  return jax.jit(probe_eval_fn(env, hidden, num_actions, chunk_steps, greedy, eval_seed=eval_seed))


def probe_eval_fn(env, hidden, num_actions, chunk_steps=400, greedy=True, eval_seed=999):
  """Un-jitted make_probe_eval body (for embedding/vmapping inside a larger program)."""
  from nanodisco import agent as compact_agent
  B = env["batch_size"]

  def eval_fn(agent_params, seed=eval_seed):
    carry, obs = env["reset"](jax.random.PRNGKey(seed))
    h = compact_agent.initial_state(B, hidden)

    def step_fn(c, rng_t):
      carry, obs, h, ep_ret, sum_ret, cnt, tot_rew = c
      out, nh = compact_agent.forward(agent_params, h, obs, num_actions)
      action = (jnp.argmax(out["logits"], axis=-1) if greedy
                else jax.random.categorical(rng_t, out["logits"], axis=-1)).astype(jnp.int32)
      ncarry, nobs, r, term = env["step"](rng_t, carry, action)
      nh = jnp.where(term[:, None], jnp.zeros_like(nh), nh)
      ep_ret = ep_ret + r
      tot_rew = tot_rew + r
      sum_ret = sum_ret + jnp.where(term, ep_ret, jnp.zeros_like(ep_ret))
      cnt = cnt + term.astype(jnp.float32)
      ep_ret = jnp.where(term, jnp.zeros_like(ep_ret), ep_ret)
      return (ncarry, nobs, nh, ep_ret, sum_ret, cnt, tot_rew), None

    rngs = jax.random.split(jax.random.PRNGKey(seed + 1), chunk_steps)
    init = (carry, obs, h, jnp.zeros(B), jnp.zeros(B), jnp.zeros(B), jnp.zeros(B))
    (_, _, _, _, sum_ret, cnt, tot_rew), _ = jax.lax.scan(step_fn, init, rngs)
    per_lane = sum_ret / jnp.maximum(cnt, 1.0)
    valid = cnt > 0
    ep_ret = jnp.sum(jnp.where(valid, per_lane, 0.0)) / jnp.maximum(jnp.sum(valid), 1.0)
    # reward rate: total reward across lanes / steps — robust for non-terminating games
    rate = jnp.sum(tot_rew) / (B * chunk_steps)
    return rate + 0.0 * ep_ret

  return eval_fn


def make_greedy_eval(env, hidden, num_actions, chunk_steps=400, eval_seed=999):
  return make_probe_eval(env, hidden, num_actions, chunk_steps, greedy=True, eval_seed=eval_seed)
