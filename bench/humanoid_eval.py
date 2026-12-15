"""Strict eval for humanoid sprint artifacts: episode reward, forward speed, distance, stability."""
import sys, pickle
import numpy as np
import jax, jax.numpy as jnp

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from brax import envs


def eval_nano(pkl_path, seeds=5, steps=1000):
  from nanodisco import agent_cont
  art = pickle.load(open(pkl_path, "rb"))
  params = art["agent"]
  env = envs.create("humanoid", backend="mjx")
  act_dim = env.action_size
  def step_fn(carry, r):
    s, h, phase = carry
    obs = s.obs
    if obs.ndim == 1:
      obs = obs[None, :]
    obs = jnp.concatenate([obs.reshape((1, -1)), jnp.full((1, 1), phase, dtype=jnp.float32)], axis=-1)
    out, nh = agent_cont.forward(params, h, obs, act_dim)
    a = out["mu"][0]
    ns = env.step(s, a)
    return (ns, nh, phase + 1.0/20), (ns.reward, ns.pipeline_state.qd[0], ns.pipeline_state.q[0], ns.done)
  rows = []
  for seed in range(seeds):
    s0 = env.reset(jax.random.PRNGKey(seed * 131))
    h0 = agent_cont.initial_state(1, 96)
    _, out = jax.jit(lambda c, rs: jax.lax.scan(step_fn, c, rs))((s0, h0, 0.0), jax.random.split(jax.random.PRNGKey(1), steps))
    rew = np.asarray(out[0]); vx = np.asarray(out[1]); x = np.asarray(out[2]); done = np.asarray(out[3])
    ep_len = int(np.argmax(done > 0.5)) + 1 if (done > 0.5).any() else steps
    rows.append({
      "reward_per_step": float(rew[:ep_len].mean()),
      "total_reward": float(rew[:ep_len].sum()),
      "speed_mean": float(vx[:ep_len].mean()),
      "speed_max_window": float(np.convolve(vx[:ep_len], np.ones(50)/50, "valid").max()) if ep_len >= 50 else float(vx[:ep_len].mean()),
      "distance": float(x[ep_len-1] - x[0]) if ep_len > 1 else 0.0,
      "episode_len": ep_len,
      "survived_frac": ep_len / steps,
    })
  return rows


def eval_ppo(pkl_path, seeds=5, steps=1000):
  art = pickle.load(open(pkl_path, "rb"))
  params = art.get("params", art)
  env = envs.create("humanoid", backend="mjx")
  act_dim = env.action_size
  if isinstance(params, dict) and "pi" in params:
    def policy(obs):
      x = obs
      for p in params["pi"][:-1]:
        x = jnp.tanh(x @ p["w"] + p["b"])
      x = x @ params["pi"][-1]["w"] + params["pi"][-1]["b"]
      return jnp.tanh(x[..., :act_dim])
  else:
    # brax ppo params: use brax network
    from brax.training.agents.ppo import networks as ppo_networks
    net = ppo_networks.make_ppo_networks(env.observation_size, env.action_size)
    import flax
    print("brax ppo artifact - using brax policy structure", flush=True)
    return None
  def rstep(s, r):
    a = policy(s.obs)
    ns = env.step(s, a)
    return ns, (ns.reward, ns.pipeline_state.qd[0], ns.pipeline_state.q[0], ns.done)
  rows = []
  for seed in range(seeds):
    s0 = env.reset(jax.random.PRNGKey(seed * 131))
    _, out = jax.jit(lambda s, rs: jax.lax.scan(rstep, s, rs))(s0, jax.random.split(jax.random.PRNGKey(1), steps))
    rew = np.asarray(out[0]); vx = np.asarray(out[1]); x = np.asarray(out[2]); done = np.asarray(out[3])
    ep_len = int(np.argmax(done > 0.5)) + 1 if (done > 0.5).any() else steps
    rows.append({
      "reward_per_step": float(rew[:ep_len].mean()),
      "total_reward": float(rew[:ep_len].sum()),
      "speed_mean": float(vx[:ep_len].mean()),
      "speed_max_window": float(np.convolve(vx[:ep_len], np.ones(50)/50, "valid").max()) if ep_len >= 50 else float(vx[:ep_len].mean()),
      "distance": float(x[ep_len-1] - x[0]) if ep_len > 1 else 0.0,
      "episode_len": ep_len,
      "survived_frac": ep_len / steps,
    })
  return rows


if __name__ == "__main__":
  pkl = sys.argv[1]
  kind = sys.argv[2] if len(sys.argv) > 2 else "nano"
  fn = eval_nano if kind == "nano" else eval_ppo
  rows = fn(pkl)
  if rows:
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    print(f"{pkl} [{kind}] {len(rows)} seeds:", flush=True)
    for k, v in agg.items():
      print(f"  {k}: {v:.3f}", flush=True)
