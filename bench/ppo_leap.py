"""PPO baseline for LeapCubeRotateZAxis (mujoco_playground) — same validated implementation
as ppo_clean.py (3.3 m/s cheetah), adapted for playground's vmapped env API."""
import os, sys, time, pickle
import jax, jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/mujoco_playground")
from mujoco_playground import manipulation

def init_net(rng, sizes):
  ps = []
  for a, b in zip(sizes[:-1], sizes[1:]):
    rng, k = jax.random.split(rng)
    w = jax.random.normal(k, (a, b), dtype=jnp.float32) * jnp.sqrt(2.0 / a)
    ps.append({"w": w, "b": jnp.zeros((b,), dtype=jnp.float32)})
  return ps, rng

def apply_net(ps, x, out_tanh=False):
  for p in ps[:-1]:
    x = jnp.tanh(x @ p["w"] + p["b"])
  x = x @ ps[-1]["w"] + ps[-1]["b"]
  return jnp.tanh(x) if out_tanh else x

def where_done(done, fresh, cur):
  def sel(f, c):
    if not isinstance(f, jnp.ndarray):
      return jax.tree.map(sel, f, c)
    if f.ndim == 0:
      return jnp.where(done, f[None], c[None])[0]
    fb = f.shape[0] == done.shape[0] if f.ndim > 0 else False
    if fb:
      sh = (slice(None),) + (None,) * (f.ndim - 1)
      return jnp.where(done[sh], f, c)
    return c
  return jax.tree.map(sel, fresh, cur)

def main():
  total_steps = int(os.environ.get("PPO_STEPS", "30000000"))
  num_envs = int(os.environ.get("PPO_ENVS", "512"))
  unroll = int(os.environ.get("PPO_UNROLL", "16"))
  epochs, minibatches = 5, 16
  lr = float(os.environ.get("PPO_LR", "3e-4"))
  rew_scale = float(os.environ.get("PPO_REWSCALE", "0.1"))
  gamma, lam, clip = 0.97, 0.95, 0.2

  env = manipulation.load("LeapCubeRotateZAxis", config_overrides={"impl": "jax"})
  act_dim = env.action_size
  probe = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), num_envs))
  import os as _os2
  _key = "privileged_state" if _os2.environ.get("MJX_PRIVILEGED", "1") == "1" else "state"
  obs_dim = probe.obs[_key].shape[-1]
  print(f"obs {obs_dim} act {act_dim}", flush=True)

  rng = jax.random.PRNGKey(0)
  pi_ps, rng = init_net(rng, [obs_dim, 256, 256, 2 * act_dim])
  v_ps, rng = init_net(rng, [obs_dim, 256, 256, 1])
  log_std = jnp.full((act_dim,), 0.0, dtype=jnp.float32)
  params = {"pi": pi_ps, "v": v_ps, "log_std": log_std}
  opt = {"m": jax.tree.map(jnp.zeros_like, params), "v": jax.tree.map(jnp.zeros_like, params), "t": 0}

  def clip_grads(g, max_norm=1.0):
    flat = jnp.concatenate([jnp.ravel(x) for x in jax.tree.leaves(g)])
    norm = jnp.sqrt(jnp.sum(flat ** 2) + 1e-12)
    return jax.tree.map(lambda x: x * jnp.minimum(1.0, max_norm / norm), g)

  def adam(p, g, opt):
    g = jax.tree.map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), g)
    g = clip_grads(g)
    opt = dict(opt); opt["t"] += 1
    opt["m"] = jax.tree.map(lambda m, gg: 0.9 * m + 0.1 * gg, opt["m"], g)
    opt["v"] = jax.tree.map(lambda v, gg: 0.999 * v + 0.001 * gg ** 2, opt["v"], g)
    t = opt["t"]
    p = jax.tree.map(lambda pp, m, v: pp - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8), p, opt["m"], opt["v"])
    return p, opt

  def norm_obs(obs, nrm):
    return jnp.clip((obs - nrm["mean"]) / jnp.sqrt(nrm["var"] + 1e-6), -10.0, 10.0)

  def rollout(params, states, rng, nrm):
    def step(carry, r):
      sts, rr = carry
      obs = norm_obs((sts.obs["privileged_state"] if "privileged_state" in sts.obs else sts.obs["state"]), nrm)
      mean = apply_net(params["pi"], obs)[:, :act_dim]
      std = jnp.exp(jnp.clip(params["log_std"], -4.0, 1.0))
      act_rng = r
      a = mean + std * jax.random.normal(act_rng, mean.shape)
      a = jnp.clip(a, -1.0, 1.0)
      val = apply_net(params["v"], obs)[:, 0]
      logp = -0.5 * jnp.sum(((a - mean) / std) ** 2, axis=-1) - jnp.sum(params["log_std"]) - 0.5 * act_dim * jnp.log(2 * jnp.pi)
      ns = jax.vmap(env.step)(sts, a)
      rew = rew_scale * jnp.nan_to_num(ns.reward, nan=0.0, posinf=0.0, neginf=0.0)
      bad = ~jnp.isfinite(ns.reward)
      donef = jnp.clip(ns.done.astype(jnp.float32) + bad.astype(jnp.float32), 0.0, 1.0)
      rawobs = ns.obs["privileged_state"] if "privileged_state" in ns.obs else ns.obs["state"]
      fresh = jax.vmap(env.reset)(jax.random.split(r, num_envs))
      ns = where_done(donef > 0.5, fresh, ns)
      return (ns, rr), (obs, a, rew, donef, val, logp, rawobs)
    (final, _), traj = jax.lax.scan(step, (states, rng), jax.random.split(rng, unroll))
    return final, traj

  def gae(traj, last_val):
    rewards, dones, vals = traj[2], traj[3], traj[4]
    def step(carry, inp):
      acc, nv = carry
      r, d, v = inp
      delta = r + gamma * (1 - d) * nv - v
      acc = delta + gamma * lam * (1 - d) * acc
      return (acc, v), acc
    _, advs = jax.lax.scan(step, (jnp.zeros_like(vals[0]), last_val), (rewards, dones, vals), reverse=True)
    return advs, advs + vals

  def ppo_loss(params, batch):
    obs, acts, old_logp, advs, rets = batch
    mean = apply_net(params["pi"], obs)[:, :act_dim]
    std = jnp.exp(jnp.clip(params["log_std"], -4.0, 1.0))
    logp = -0.5 * jnp.sum(((acts - mean) / std) ** 2, axis=-1) - jnp.sum(params["log_std"]) - 0.5 * act_dim * jnp.log(2 * jnp.pi)
    ratio = jnp.exp(logp - old_logp)
    advs = (advs - jnp.mean(advs)) / (jnp.std(advs) + 1e-8)
    pg = -jnp.mean(jnp.minimum(ratio * advs, jnp.clip(ratio, 1 - clip, 1 + clip) * advs))
    v = apply_net(params["v"], obs)[:, 0]
    vl = jnp.mean((v - rets) ** 2)
    ent = jnp.mean(jnp.sum(params["log_std"]) + 0.5 * act_dim * jnp.log(2 * jnp.pi * jnp.e))
    return pg + 0.25 * vl - 1e-2 * ent

  @jax.jit
  def train_step(params, opt, states, rng, nrm):
    sts, traj = rollout(params, states, rng, nrm)
    last_val = apply_net(params["v"], norm_obs((sts.obs["privileged_state"] if "privileged_state" in sts.obs else sts.obs["state"]), nrm))[:, 0]
    advs, rets = gae(traj, last_val)
    raw = traj[6]
    bm = jnp.mean(raw.reshape((-1, raw.shape[-1])), axis=0)
    bv = jnp.mean(jnp.square(raw.reshape((-1, raw.shape[-1]))), axis=0) - bm ** 2
    fl = lambda x: x.reshape((-1,) + x.shape[2:])
    data = (fl(traj[0]), fl(traj[1]), fl(traj[5]), fl(advs), fl(rets))
    n = data[0].shape[0]
    mb = n // minibatches
    def epoch_step(carry, ep_rng):
      p, o = carry
      perm = jax.random.permutation(ep_rng, n)
      def mb_step(carry2, i):
        p2, o2 = carry2
        idx = jax.lax.dynamic_slice_in_dim(perm, i * mb, mb)
        batchm = tuple(jnp.take(d, idx, axis=0) for d in data)
        g = jax.grad(ppo_loss)(p2, batchm)
        p2, o2 = adam(p2, g, o2)
        return (p2, o2), None
      (p, o), _ = jax.lax.scan(mb_step, (p, o), jnp.arange(minibatches))
      return (p, o), None
    (params, opt), _ = jax.lax.scan(epoch_step, (params, opt), jax.random.split(rng, epochs))
    return params, opt, sts, jnp.mean(traj[2]), bm, bv

  states = probe
  nrm = {"mean": jnp.zeros((obs_dim,), dtype=jnp.float32), "var": jnp.ones((obs_dim,), dtype=jnp.float32)}
  steps_per_iter = num_envs * unroll
  iters = total_steps // steps_per_iter
  print(f"PPO leap: {iters} iters x {steps_per_iter}", flush=True)
  t0 = time.time()
  best = [-1e9]; nanc = [0]; curve = []
  for it in range(iters):
    rng, kr = jax.random.split(rng)
    params, opt, states, mr, bm, bv = train_step(params, opt, states, kr, nrm)
    jax.block_until_ready(mr)
    w = max(1.0 / (it + 2), 0.005)
    nrm = {"mean": (1 - w) * nrm["mean"] + w * bm, "var": (1 - w) * nrm["var"] + w * bv}
    if it % 10 == 0:
      el = time.time() - t0
      ds = (it + 1) * steps_per_iter
      print(f"iter {it}: {ds/1e6:.2f}M steps, mean scaled reward {float(mr):.3f}, {ds/el:,.0f} trans/s", flush=True)
    if it % 25 == 24:
      ds = (it + 1) * steps_per_iter
      curve.append((ds, float(mr)))
      if float(mr) == float(mr):
        pickle.dump({"curve": curve, "params": jax.tree.map(np.asarray, params), "nrm": jax.tree.map(np.asarray, nrm), "steps": ds},
                    open("artifacts/ppo_leap_priv_ckpt.pkl", "wb"))
      if float(mr) != float(mr):
        nanc[0] += 1
        if nanc[0] >= 3:
          print("diverged", flush=True); break
  pickle.dump({"curve": curve, "params": jax.tree.map(np.asarray, params), "nrm": jax.tree.map(np.asarray, nrm)},
              open("artifacts/ppo_leap_priv.pkl", "wb"))
  print("done", curve[-3:], flush=True)

if __name__ == "__main__":
  main()
