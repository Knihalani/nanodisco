"""Fast jitted eval: deterministic rollout reward stats for ppo/nano agents."""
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
  env = envs.create("backflip", backend=__import__("os").environ.get("BRAX_BACKEND", "generalized"))
  act_dim = env.action_size
  art = pickle.load(open(agent_path, "rb"))
  params = art.get("agent", art.get("params", art))

  nrm = art.get("nrm", None)
  if nrm is not None:
    nm = jnp.asarray(nrm["mean"]); nv = jnp.asarray(nrm["var"])
  if kind == "ppo":
    def policy(obs):
      x = obs
      if nrm is not None:
        x = jnp.clip((x - nm) / jnp.sqrt(nv + 1e-6), -10.0, 10.0)
      for p in params["pi"][:-1]:
        x = jnp.tanh(x @ p["w"] + p["b"])
      x = x @ params["pi"][-1]["w"] + params["pi"][-1]["b"]
      return jnp.tanh(x[..., :act_dim])

    def rstep(s, r):
      ns = env.step(s, policy(s.obs))
      return ns, (ns.reward, ns.info.get("cum_rotation", jnp.asarray(0.0)))
    h0 = None
  else:
    from nanodisco import agent_cont
    HIDDEN = 96

    def rstep(carry, r):
      s, h, phase = carry
      obs = s.obs
      if obs.ndim == 1:
        obs = obs[None, :]
      import os as _os
      obs = jnp.concatenate([obs.reshape((1, -1)) / float(_os.environ.get("OBS_SCALE", "1.0")), jnp.full((1, 1), phase, dtype=jnp.float32)], axis=-1)
      out, nh = agent_cont.forward(params, h, obs, act_dim)
      a = out["mu"][0]
      ns = env.step(s, a)
      nphase = jnp.mod(phase + 1.0 / 20, 1.0)
      dval = jnp.any(jnp.asarray(ns.done) > 0)
      nh = jax.lax.cond(dval, lambda x: jnp.zeros_like(x), lambda x: x, nh)
      nphase = jnp.where(dval, 0.0, nphase)
      return (ns, nh, nphase), (ns.reward, ns.info.get("cum_rotation", jnp.asarray(0.0)))

  if kind == "ppo":
    rollout = jax.jit(lambda s0, rs: jax.lax.scan(rstep, s0, rs))
    s0 = env.reset(jax.random.PRNGKey(0))
    (_f, (rews, crot)) = rollout(s0, jax.random.split(jax.random.PRNGKey(1), steps))
  else:
    from nanodisco import agent_cont
    h0 = agent_cont.initial_state(1, 96)
    rollout = jax.jit(lambda c, rs: jax.lax.scan(rstep, c, rs))
    s0 = env.reset(jax.random.PRNGKey(0))
    (_f, (rews, crot)) = rollout((s0, h0, 0.0), jax.random.split(jax.random.PRNGKey(1), steps))

  rews = np.asarray(rews).reshape(-1)
  crot = np.asarray(crot).reshape(-1)
  print(f"{kind} eval {steps} steps: mean reward/step {np.mean(rews):.4f}, total {np.sum(rews):.2f}, "
        f"max cumrot {np.max(crot):.2f} rad = {np.max(crot)/6.283:.1%} of full flip, final cumrot {crot[-1]:.2f}")


if __name__ == "__main__":
  main()
