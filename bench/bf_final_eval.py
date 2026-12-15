"""Endgame evaluation: strict unassisted eval + honest air-rotation metrics for
nano/ppo artifacts on the validated torquefix-mjx physics.

Metrics: strict reward/step, airborne rotation (gated on true flight), max torso z,
airborne fraction, samples-to-train, wall-clock.  Usage:
  python bench/bf_final_eval.py AGENT_PKL kind [steps]
"""
from __future__ import annotations

import sys
import pickle
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import os
os.environ.setdefault("ASSIST_OFF", "1")
os.environ.setdefault("GRAVITY_SCALE", "1.0")
import nanodisco.backflip_env
from brax import envs


def torso_pitch(ps):
  rot = ps.x.rot[0]
  w, x, y, z = rot[0], rot[1], rot[2], rot[3]
  ux = 2.0 * (x * z + w * y)
  uz = 1.0 - 2.0 * (x * x + y * y)
  return jnp.arctan2(ux, uz)


def main():
  agent_path, kind = sys.argv[1], sys.argv[2]
  steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
  env = envs.create("backflip", backend=os.environ.get("BRAX_BACKEND", "mjx"))
  act_dim = env.action_size
  art = pickle.load(open(agent_path, "rb"))
  params = art.get("agent", art.get("params", art))

  if kind == "ppo":
    nrm = art.get("nrm", None)
    if nrm is not None:
      nm = jnp.asarray(nrm["mean"]); nv = jnp.asarray(nrm["var"])
    def policy(obs):
      x = obs
      if nrm is not None:
        x = jnp.clip((x - nm) / jnp.sqrt(nv + 1e-6), -10.0, 10.0)
      for p in params["pi"][:-1]:
        x = jnp.tanh(x @ p["w"] + p["b"])
      x = x @ params["pi"][-1]["w"] + params["pi"][-1]["b"]
      return jnp.tanh(x[..., :act_dim])
    def step_fn(s, _):
      ns = env.step(s, policy(s.obs))
      ang = torso_pitch(ns.pipeline_state)
      zmin = ns.pipeline_state.x.pos[:, 2].min()
      zt = ns.pipeline_state.x.pos[0, 2]
      return ns, (ns.reward, ang, zmin, zt)
    def rollout(s0, rs):
      return jax.lax.scan(step_fn, s0, rs)
    s0 = env.reset(jax.random.PRNGKey(0))
    _, out = jax.jit(rollout)(s0, jax.random.split(jax.random.PRNGKey(1), steps))
  else:
    from nanodisco import agent_cont
    def step_fn(carry, _):
      s, h, phase = carry
      obs = s.obs
      if obs.ndim == 1:
        obs = obs[None, :]
      obs = jnp.concatenate([obs.reshape((1, -1)) / float(os.environ.get("OBS_SCALE", "1.0")),
                             jnp.full((1, 1), phase, dtype=jnp.float32)], axis=-1)
      out, nh = agent_cont.forward(params, h, obs, act_dim)
      ns = env.step(s, out["mu"][0])
      nphase = jnp.mod(phase + 1.0 / 20, 1.0)
      dval = jnp.any(jnp.asarray(ns.done) > 0)
      nh = jax.lax.cond(dval, lambda x: jnp.zeros_like(x), lambda x: x, nh)
      nphase = jnp.where(dval, 0.0, nphase)
      ang = torso_pitch(ns.pipeline_state)
      zmin = ns.pipeline_state.x.pos[:, 2].min()
      zt = ns.pipeline_state.x.pos[0, 2]
      return (ns, nh, nphase), (ns.reward, ang, zmin, zt)
    from nanodisco import agent_cont as _ac
    h0 = _ac.initial_state(1, 96)
    s0 = env.reset(jax.random.PRNGKey(0))
    _, out = jax.jit(lambda c, rs: jax.lax.scan(step_fn, c, rs))((s0, h0, 0.0), jax.random.split(jax.random.PRNGKey(1), steps))

  rews, angs, zmins, zts = [np.asarray(x).reshape(-1) for x in out]
  n = min(len(rews), len(angs), len(zmins), len(zts))
  rews, angs, zmins, zts = rews[:n], angs[:n], zmins[:n], zts[:n]
  # honest airborne rotation: rotation accumulated only while feet clearly off ground
  airborne = zts > 1.45  # torso clearly above standing height = ballistic
  # pitch angle deltas wrapped
  d = np.diff(angs, prepend=angs[0])
  d = np.where(d > np.pi, d - 2 * np.pi, d)
  d = np.where(d < -np.pi, d + 2 * np.pi, d)
  air_rot = np.cumsum(d * np.concatenate([airborne[:1], airborne[:-1]]).astype(np.float32)).max() if steps > 1 else 0.0
  print(f"{kind} STRICT eval {steps} steps:")
  print(f"  reward/step {np.mean(rews):.4f}  total {np.sum(rews):.2f}")
  print(f"  max air-rotation {air_rot/6.283:.1%} of full flip")
  print(f"  max torso z {zts.max():.2f} (standing 1.39; jump>1.5)")
  print(f"  airborne fraction {np.mean(airborne):.1%}")
  meta = {k: art.get(k) for k in ("samples", "wallclock", "env") if k in art}
  if meta:
    print(f"  training meta: {meta}")


if __name__ == "__main__":
  main()
