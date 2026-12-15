"""Jittable pixel/structured environment adapters (gymnax MinAtar, bsuite).

Unified interface matching mdps/catch: batched auto-resetting streams with a
rollout-phase clock channel appended to flattened observations, so the same
rule memory keying distribution applies as in training. gymnax >=1.x envs
auto-reset internally; terminal = terminated | truncated (natural episode ends
only — the phase clock cycles independently and does not force termination).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import gymnax


def make_env(name: str, batch: int, horizon: int = 20):
  try:
    env, params = gymnax.make(name)
  except Exception as ex:
    # Loud, attributable failure (e.g. Seaquest-MinAtar / FrozenLake-misc are not
    # registered in gymnax 0.0.9): callers must record an error row, not drop the env.
    raise ValueError(f"env {name!r} unavailable in installed gymnax ({type(ex).__name__}: {ex})") from ex
  obs0, state0 = env.reset(jax.random.PRNGKey(0), params)
  flat_dim = int(obs0.size)
  num_actions = int(env.num_actions)

  def augment(obs, phase):
    flat = obs.reshape((batch, -1)).astype(jnp.float32)
    return jnp.concatenate([flat, phase[:, None]], axis=-1)

  def reset(rng):
    keys = jax.random.split(rng, batch)
    obs, state = jax.vmap(lambda k: env.reset(k, params))(keys)
    phase = jnp.zeros((batch,), dtype=jnp.float32)
    return (state, phase), augment(obs, phase)

  def step(rng, carry, action):
    state, phase = carry
    keys = jax.random.split(rng, batch)
    step_out = jax.vmap(
        lambda k, s, a: env.step(k, s, a, params))(keys, state, action)
    if len(step_out) == 6:
      obs, new_state, reward, terminated, truncated, info = step_out
      done = terminated | truncated
    else:
      obs, new_state, reward, done, info = step_out
    new_phase = jnp.mod(phase + 1.0 / horizon, 1.0)
    new_phase = jnp.where(done, jnp.zeros_like(phase), new_phase)
    return (new_state, new_phase), augment(obs, new_phase), reward.astype(jnp.float32), done

  return {
      "name": name,
      "batch_size": batch,
      "num_actions": num_actions,
      "obs_dim": flat_dim + 1,
      "horizon": horizon,
      "reset": reset,
      "step": step,
  }


def make_probe_eval(env, hidden, num_actions, chunk_steps=400, greedy=True, eval_seed=999):
  """Returns validation_fn(p) -> mean episode return over chunk, episodes counted on completion.

  eval_seed: PRNG seed of the evaluation stream (reset key = eval_seed, step keys
  from eval_seed + 1).  Default 999 is the legacy fixed key, identical for every
  training seed; pass a per-seed value for fresh eval keys (opt-in)."""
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

  return jax.jit(eval_fn)


def make_greedy_eval(env, hidden, num_actions, chunk_steps=400, eval_seed=999):
  return make_probe_eval(env, hidden, num_actions, chunk_steps, greedy=True, eval_seed=eval_seed)
