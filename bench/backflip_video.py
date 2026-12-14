"""Render a backflip rollout video for a trained agent.

Usage: python bench/backflip_video.py AGENT_PKL OUT_MP4 [steps] [kind]
  kind: ppo (clean MLP policy) or nano (probe agent + rule)
Saves side-by-side ready mp4 at ~30fps.
"""
from __future__ import annotations

import sys
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import imageio

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.backflip_env  # registers
from brax import envs
from brax.io.image import render_array


def rollout_ppo(env, params, steps, seed=0):
  act_dim = env.action_size

  def policy(obs):
    x = obs
    for p in params["pi"][:-1]:
      x = jnp.tanh(x @ p["w"] + p["b"])
    x = x @ params["pi"][-1]["w"] + params["pi"][-1]["b"]
    return jnp.tanh(x[..., :act_dim])

  def rstep(s, r):
    a = policy(s.obs)
    ns = env.step(s, a)
    return ns, ((ns.pipeline_state.q, ns.pipeline_state.qd), ns.reward)

  rollout = jax.jit(lambda s0, rs: jax.lax.scan(rstep, s0, rs))
  s0 = env.reset(jax.random.PRNGKey(seed))
  rs = jax.random.split(jax.random.PRNGKey(1), steps)
  (_final, (states, rewards)) = rollout(s0, rs)
  return states, rewards


def rollout_nano(env, art, steps, seed=0):
  """art: deploy artifact with trained agent params."""
  from nanodisco import agent_cont
  act_dim = env.action_size
  params = art["agent"]
  HIDDEN = 96

  def rstep(carry, r):
    s, h, phase = carry
    obs = s.obs
    if obs.ndim == 1:
      obs = obs[None, :]
    obs = jnp.concatenate([obs.reshape((1, -1)) / 5.0, jnp.full((1, 1), phase, dtype=jnp.float32)], axis=-1)
    out, nh = agent_cont.forward(params, h, obs, act_dim)
    a = out["mu"][0]
    ns = env.step(s, a)
    nphase = jnp.mod(phase + 1.0 / 20, 1.0)
    done = (ns.done.astype(jnp.float32) > 0.5) if hasattr(ns.done, 'astype') else ns.done
    dval = jnp.any(jnp.asarray(done) > 0)
    nh = jax.lax.cond(dval, lambda x: jnp.zeros_like(x), lambda x: x, nh)
    nphase = jnp.where(dval, 0.0, nphase)
    return (ns, nh, nphase), ((ns.pipeline_state.q, ns.pipeline_state.qd), ns.reward)

  s0 = env.reset(jax.random.PRNGKey(seed))
  h0 = agent_cont.initial_state(1, HIDDEN)
  rollout = jax.jit(lambda c, rs: jax.lax.scan(rstep, c, rs))
  rs = jax.random.split(jax.random.PRNGKey(1), steps)
  (_f, (states, rewards)) = rollout((s0, h0, 0.0), rs)
  return states, rewards


def main():
  agent_path = sys.argv[1]
  out_mp4 = sys.argv[2]
  steps = int(sys.argv[3]) if len(sys.argv) > 3 else 300
  env = envs.create("backflip")
  art = pickle.load(open(agent_path, "rb"))
  params = art.get("agent", art.get("params", art))
  kind = sys.argv[4] if len(sys.argv) > 4 else "ppo"
  if kind == "nano":
    states, rewards = rollout_nano(env, art, steps)
  else:
    states, rewards = rollout_ppo(env, params, steps)
  import types
  nfr = min(int(np.asarray(rewards).shape[0]), steps)
  qs, qds = states
  single = [types.SimpleNamespace(q=np.asarray(qs[i]), qd=np.asarray(qds[i])) for i in range(nfr)]
  imgs = render_array(env.sys, single, width=480, height=360)
  rewards = np.asarray(rewards)
  imageio.mimwrite(out_mp4, [np.asarray(im) for im in imgs], fps=30, quality=7)
  print(f"saved {out_mp4}: {len(imgs)} frames, mean reward {float(np.mean(rewards)):.3f}, total {float(np.sum(rewards)):.1f}")


if __name__ == "__main__":
  main()
