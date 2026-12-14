"""Compare trained agents on the backflip env: deterministic eval rollout stats.

Usage: python bench/bf_eval.py AGENT_PKL kind [steps]
kind: ppo or nano.  Prints mean/total reward + flip completion stats.
"""
from __future__ import annotations

import sys
import pickle
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.backflip_env
from brax import envs


def main():
  agent_path, kind = sys.argv[1], sys.argv[2]
  steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
  env = envs.create("backflip")
  act_dim = env.action_size
  art = pickle.load(open(agent_path, "rb"))
  params = art.get("agent", art.get("params", art))

  if kind == "ppo":
    def act(obs, h):
      x = obs
      for p in params["pi"][:-1]:
        x = jnp.tanh(x @ p["w"] + p["b"])
      x = x @ params["pi"][-1]["w"] + params["pi"][-1]["b"]
      return jnp.tanh(x[..., :act_dim]), h
    h0 = None
  else:
    from nanodisco import agent_cont
    HIDDEN = 96
    def act(obs, h):
      obs2 = jnp.concatenate([obs.reshape((1, -1)), jnp.zeros((1, 1), dtype=jnp.float32)], axis=-1) / 1.0
      # note: obs normalization uses the deploy-time OBS_SCALE convention; use raw/5
      obs2 = jnp.concatenate([obs.reshape((1, -1)) / 5.0, jnp.zeros((1, 1), dtype=jnp.float32)], axis=-1)
      out, nh = agent_cont.forward(params, h, obs2, act_dim)
      return out["mu"][0], nh
    h0 = agent_cont.initial_state(1, HIDDEN)

  s = env.reset(jax.random.PRNGKey(0))
  h = h0
  rewards, cumrots, dones = [], [], 0
  phase = 0.0
  for i in range(steps):
    a, h = act(s.obs, h)
    s = env.step(s, a)
    rewards.append(float(np.asarray(s.reward)))
    cr = s.info.get("cum_rot", None)
    if cr is not None:
      cumrots.append(float(np.asarray(cr)))
    if float(np.asarray(s.done)) > 0:
      dones += 1
      if kind == "nano":
        h = h0
  print(f"{kind} eval: mean reward/step {np.mean(rewards):.4f}, total {np.sum(rewards):.1f}, "
        f"max cumrot {max(cumrots) if cumrots else 0:.2f} rad ({max(cumrots)/6.283:.2%} of flip), episodes {dones+1}")


if __name__ == "__main__":
  main()
