"""Render stock-humanoid sprint rollouts (nano or ppo artifact) with speed overlay."""
from __future__ import annotations
import os, sys, pickle
import jax, jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from brax import envs


def rollout_nano(env, art, steps, seed=0):
  from nanodisco import agent_cont
  act_dim = env.action_size
  params = art["agent"]
  def step_fn(carry, r):
    s, h, phase = carry
    obs = s.obs
    if obs.ndim == 1:
      obs = obs[None, :]
    obs = jnp.concatenate([obs.reshape((1, -1)), jnp.full((1, 1), phase, dtype=jnp.float32)], axis=-1)
    out, nh = agent_cont.forward(params, h, obs, act_dim)
    a = out["mu"][0]
    ns = env.step(s, a)
    return (ns, nh, phase + 1.0/20), ((ns.pipeline_state.q, ns.pipeline_state.qd), ns.reward)
  s0 = env.reset(jax.random.PRNGKey(seed))
  h0 = agent_cont.initial_state(1, 96)
  _, (states, rews) = jax.jit(lambda c, rs: jax.lax.scan(step_fn, c, rs))((s0, h0, 0.0), jax.random.split(jax.random.PRNGKey(1), steps))
  return states, rews


def rollout_ppo(env, params, steps, seed=0, nrm=None):
  act_dim = env.action_size
  if isinstance(params, tuple):
    import jax as _jax
    if not hasattr(_jax, "device_put_replicated"):
      _jax.device_put_replicated = lambda x, devices: _jax.device_put(x, devices[0] if isinstance(devices, (list, tuple)) else devices)
    from brax.training.agents.ppo import networks as ppo_networks
    net = ppo_networks.make_ppo_networks(env.observation_size, env.action_size)
    make_policy = ppo_networks.make_inference_fn(net)
    _pol = make_policy(params, deterministic=True)
    def policy(obs):
      a, _ = _pol(obs, jax.random.PRNGKey(0))
      return a[0] if a.ndim > 1 and a.shape[0] == 1 else a
  else:
    def policy(obs):
      if nrm is not None:
        obs = jnp.clip((obs - jnp.asarray(nrm["mean"])) / jnp.sqrt(jnp.asarray(nrm["var"]) + 1e-6), -10.0, 10.0)
      x = obs
      for p in params["pi"][:-1]:
        x = jnp.tanh(x @ p["w"] + p["b"])
      x = x @ params["pi"][-1]["w"] + params["pi"][-1]["b"]
      return jnp.tanh(x[..., :act_dim])
  def rstep(s, r):
    a = policy(s.obs)
    ns = env.step(s, a)
    return ns, ((ns.pipeline_state.q, ns.pipeline_state.qd), ns.reward)
  s0 = env.reset(jax.random.PRNGKey(seed))
  _, (states, rews) = jax.jit(lambda s, rs: jax.lax.scan(rstep, s, rs))(s0, jax.random.split(jax.random.PRNGKey(1), steps))
  return states, rews


def main():
  pkl_path, out_mp4 = sys.argv[1], sys.argv[2]
  steps = int(sys.argv[3]) if len(sys.argv) > 3 else 600
  kind = sys.argv[4] if len(sys.argv) > 4 else "nano"
  seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
  env = envs.create(os.environ.get("EVAL_ENV", "humanoid"), backend=os.environ.get("EVAL_BACKEND", "generalized"))
  art = pickle.load(open(pkl_path, "rb"))
  if kind == "nano":
    states, rews = rollout_nano(env, art, steps, seed)
  else:
    params = art.get("params", art)
    states, rews = rollout_ppo(env, params, steps, seed, nrm=art.get("nrm", None))
  qs, qds = states
  q_list = [(np.asarray(qs[i]), np.asarray(qds[i])) for i in range(steps)]
  # speed overlay: forward velocity qd[0], cumulative distance q[0]
  overlay = []
  for i in range(steps):
    vx = float(np.asarray(qds[i])[0])
    dist = float(np.asarray(qs[i])[0])
    overlay.append({"rot": vx, "rew": float(np.asarray(rews[i])), "dist": dist})
  from bench.prorender import render_tracked
  render_tracked(env.sys, q_list, out_mp4, width=640, height=480, fps=30, overlay=overlay, cam_dist=float(os.environ.get("CAM_DIST", "4.2")))
  vx_mean = float(np.mean([float(np.asarray(qds[i])[0]) for i in range(steps // 2, steps)]))
  print(f"rendered {out_mp4}: mean speed 2nd-half {vx_mean:.2f} m/s, mean reward {float(np.asarray(rews).mean()):.2f}/step", flush=True)


if __name__ == "__main__":
  main()
