"""Final endgame render: best-of-N unassisted rollouts, tracking camera, stats.

Usage: python bench/final_render.py AGENT_PKL KIND OUT_MP4 [steps] [nseeds]
  KIND: ppo or nano.  Writes mp4 + prints trajectory stats json line.
"""
import sys, os, pickle, json

os.environ.setdefault("ASSIST_OFF", "1")  # unassisted, honest flips
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.backflip_env  # registers
from brax import envs
from bench.prorender import render_tracked
import types


def rollout_ppo(env, params, nrm, steps, seed):
  act_dim = env.action_size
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
  def rstep(s, r):
    ns = env.step(s, policy(s.obs))
    return ns, ((ns.pipeline_state.q, ns.pipeline_state.qd), ns.reward,
                ns.info.get("cum_air_rotation", ns.info.get("cum_rotation", jnp.asarray(0.0))))
  rollout = jax.jit(lambda s0, rs: jax.lax.scan(rstep, s0, rs))
  s0 = env.reset(jax.random.PRNGKey(seed))
  rs = jax.random.split(jax.random.PRNGKey(seed + 1), steps)
  (_f, (states, rewards, cumrot)) = rollout(s0, rs)
  return states, rewards, cumrot


def rollout_nano(env, art, steps, seed):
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
    a = out["mu"]
    if a.ndim == 3: a = a[0]
    if a.ndim == 1: a = a[None, :]
    ns = env.step(s, a)
    nphase = jnp.mod(phase + 1.0 / 20, 1.0)
    done = jnp.any(jnp.asarray(ns.done) > 0)
    nh = jnp.where(done, jnp.zeros_like(nh), nh)
    return (ns, nh, nphase), ((ns.pipeline_state.q, ns.pipeline_state.qd), ns.reward,
                              ns.info.get("cum_air_rotation", ns.info.get("cum_rotation", jnp.asarray(0.0))))
  rollout = jax.jit(lambda c0, rs: jax.lax.scan(rstep, c0, rs))
  s0 = env.reset(jax.random.PRNGKey(seed))
  h0 = agent_cont.initial_state(1, HIDDEN)
  rs = jax.random.split(jax.random.PRNGKey(seed + 1), steps)
  (_f, (states, rewards, cumrot)) = rollout((s0, h0, jnp.asarray(0.0, dtype=jnp.float32)), rs)
  return states, rewards, cumrot


def main():
  art_path, kind, out_mp4 = sys.argv[1], sys.argv[2], sys.argv[3]
  steps = int(sys.argv[4]) if len(sys.argv) > 4 else 600
  nseeds = int(sys.argv[5]) if len(sys.argv) > 5 else 4
  art = pickle.load(open(art_path, "rb"))
  env = envs.create("backflip", batch_size=1)

  best = None
  stats_all = []
  for seed in range(nseeds):
    if kind == "ppo":
      params = art.get("params", art)
      states, rewards, cumrot = rollout_ppo(env, params, art.get("nrm"), steps, seed)
    else:
      states, rewards, cumrot = rollout_nano(env, art, steps, seed)
    rew = np.asarray(rewards).reshape(-1)
    cr = np.asarray(cumrot).reshape(-1)
    maxrot = float(np.max(cr)) / (2 * np.pi)
    tot = float(np.sum(rew))
    stats_all.append({"seed": seed, "total_reward": tot, "mean_step": float(np.mean(rew)),
                      "max_rotations": maxrot, "final_cumrot": float(cr[-1]) / (2 * np.pi)})
    score = tot + 50.0 * maxrot  # prefer complete rotation then reward
    if best is None or score > best[0]:
      best = (score, seed, states, cumrot, rewards)
  print("STATS " + json.dumps({"per_seed": stats_all, "best_seed": best[1]}))

  # unbatch q/qd -> list of frames
  qs, qds = best[2]
  qs, qds = np.asarray(qs), np.asarray(qds)
  if qs.ndim == 3:
    qs = qs[:, 0]; qds = qds[:, 0]
  q_qd_list = [(qs[i], qds[i]) for i in range(len(qs))]
  _cr = np.asarray(cumrot).reshape(-1) if 'cumrot' in dir() else None
  center = None
  try:
    import numpy as _np
    cr = _np.asarray(best[3]).reshape(-1)
    center = int(_np.argmax(_np.diff(_np.concatenate([[0.0], cr])))) if len(cr) > 2 else None
  except Exception:
    center = None
  _rewr = np.asarray(best[4]).reshape(-1)
  _rew = _rewr[:len(qs)] if len(_rewr) >= len(qs) else np.zeros(len(qs))
  _cr2 = np.asarray(best[3]).reshape(-1)
  if len(_cr2) < len(qs): _cr2 = np.concatenate([_cr2, np.full(len(qs) - len(_cr2), _cr2[-1] if len(_cr2) else 0.0)])
  overlay = [{"rot": float(_cr2[i]) / (2 * np.pi), "rew": float(_rew[i])} for i in range(len(qs))]
  nfr = render_tracked(env.sys, q_qd_list, out_mp4, width=640, height=480, fps=30, slowmo_center=center, overlay=overlay)
  print(f"rendered {nfr} frames -> {out_mp4}")


if __name__ == "__main__":
  main()
