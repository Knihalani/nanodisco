"""Clean minimal PPO for Brax envs — reference baseline, fully JAX-native.

Standard clipping PPO with GAE, Gaussian policy, minibatch epochs.
Canonical config: brax halfcheetah reaches ~3000-4500 episode reward at 5M steps.
"""

from __future__ import annotations

import os
import sys
import time
import pickle

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from brax import envs
import nanodisco.backflip_env  # registers backflip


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


def main():
  env_name = sys.argv[1] if len(sys.argv) > 1 else "halfcheetah"
  outname = os.environ.get("OUTNAME", env_name)
  total_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3_000_000
  num_envs = int(os.environ.get("PPO_ENVS", "1024"))
  unroll = int(os.environ.get("PPO_UNROLL", "16"))
  epochs = 5
  minibatches = 16
  lr = float(os.environ.get("PPO_LR", "1e-3"))
  gamma, lam, clip = 0.97, 0.95, 0.2

  env = envs.create(env_name, batch_size=num_envs, backend=os.environ.get("BRAX_BACKEND", "generalized"))
  act_dim = env.action_size
  obs_dim = env.reset(jax.random.PRNGKey(0)).obs.shape[-1]

  rng = jax.random.PRNGKey(0)
  pi_ps, rng = init_net(rng, [obs_dim, 256, 256, 2 * act_dim])
  v_ps, rng = init_net(rng, [obs_dim, 256, 256, 1])
  warm = sys.argv[3] if len(sys.argv) > 3 else None
  warm_logstd = None
  warm_nrm = None
  if warm:
    wa = pickle.load(open(warm, "rb"))
    wp = wa.get("params", wa)
    pi_ps = jax.tree.map(jnp.asarray, wp["pi"])
    v_ps = jax.tree.map(jnp.asarray, wp["v"])
    warm_logstd = wp.get("log_std", None)
    warm_nrm = wa.get("nrm", None)
    print(f"warm-starting from {warm}")
  log_std = jnp.full((act_dim,), float(os.environ.get("PPO_LOGSTD0", "0.0")), dtype=jnp.float32)
  params = {"pi": pi_ps, "v": v_ps, "log_std": jnp.asarray(warm_logstd) if warm_logstd is not None else log_std}

  opt = {"m": jax.tree.map(jnp.zeros_like, params), "v": jax.tree.map(jnp.zeros_like, params), "t": 0}

  def clip_grads(g, max_norm=1.0):
    flat = jnp.concatenate([jnp.ravel(x) for x in jax.tree.leaves(g)])
    norm = jnp.sqrt(jnp.sum(flat ** 2) + 1e-12)
    scale = jnp.minimum(1.0, max_norm / norm)
    return jax.tree.map(lambda x: x * scale, g)

  def adam(p, g, opt, lr=lr):
    g = jax.tree.map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), g)
    g = clip_grads(g)
    opt = dict(opt)
    opt["t"] += 1
    opt["m"] = jax.tree.map(lambda m, gg: 0.9 * m + 0.1 * gg, opt["m"], g)
    opt["v"] = jax.tree.map(lambda v, gg: 0.999 * v + 0.001 * gg ** 2, opt["v"], g)
    t = opt["t"]
    p = jax.tree.map(
        lambda pp, m, v: pp - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8),
        p, opt["m"], opt["v"])
    return p, opt

  def norm_obs(obs, nrm):
    return jnp.clip((obs - nrm['mean']) / jnp.sqrt(nrm['var'] + 1e-6), -10.0, 10.0)

  def rollout(params, env_state, rng, nrm):
    def step(carry, r):
      es, rr = carry
      obs = norm_obs(es.obs, nrm)
      mean = apply_net(params["pi"], obs)[:, :act_dim]
      std = jnp.exp(jnp.clip(params["log_std"], -4.0, 1.0))
      act_rng, env_rng = jax.random.split(r)
      a = mean + std * jax.random.normal(act_rng, mean.shape)
      a = jnp.clip(a, -1.0, 1.0)
      val = apply_net(params["v"], obs)[:, 0]
      logp = -0.5 * jnp.sum(((a - mean) / std) ** 2, axis=-1) - jnp.sum(params["log_std"]) - 0.5 * act_dim * jnp.log(2 * jnp.pi)
      nes = env.step(es, a)
      rew = 0.1 * jnp.nan_to_num(nes.reward, nan=0.0, posinf=0.0, neginf=0.0)
      bad = (~jnp.isfinite(nes.reward)) | (jnp.any(~jnp.isfinite(nes.obs), axis=-1))
      donef = jnp.clip(nes.done.astype(jnp.float32) + bad.astype(jnp.float32), 0.0, 1.0)
      return (nes, rr), (obs, a, rew, donef, val, logp, es.obs)
    (final_es, _), traj = jax.lax.scan(step, (env_state, rng), jax.random.split(rng, unroll))
    return final_es, traj

  def gae(traj, last_val):
    rewards, dones, vals = traj[2], traj[3], traj[4]
    def step(carry, inp):
      gae_acc, next_v = carry
      r, d, v = inp
      delta = r + gamma * (1 - d) * next_v - v
      gae_acc = delta + gamma * lam * (1 - d) * gae_acc
      return (gae_acc, v), gae_acc
    _, advs = jax.lax.scan(step, (jnp.zeros_like(vals[0]), last_val),
                           (rewards, dones, vals), reverse=True)
    rets = advs + vals
    return advs, rets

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
    return pg + 0.25 * vl - float(os.environ.get("PPO_ENT", "1e-2")) * ent

  @jax.jit
  def train_step(params, opt, env_state, rng, nrm):
    es, traj = rollout(params, env_state, rng, nrm)
    last_val = apply_net(params["v"], norm_obs(es.obs, nrm))[:, 0]
    advs, rets = gae(traj, last_val)
    raw = traj[6]
    bm = jnp.mean(raw.reshape((-1, raw.shape[-1])), axis=0)
    bv = jnp.mean(jnp.square(raw.reshape((-1, raw.shape[-1]))), axis=0) - bm ** 2
    obs, acts = traj[0], traj[1]
    # flatten (T,B,...) -> (T*B,...)
    fl = lambda x: x.reshape((-1,) + x.shape[2:])
    data = (fl(obs), fl(acts), fl(traj[5]), fl(advs), fl(rets))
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
    raw_flat = fl(traj[0])  # NOTE: traj obs are normalized; stats updated from env obs below
    return params, opt, es, jnp.mean(traj[2]), bm, bv

  state = env.reset(jax.random.PRNGKey(1))
  if warm_nrm is not None:
    wn = warm_nrm
  else:
    wn = None
  if wn is not None:
    nrm = {"mean": jnp.asarray(wn["mean"]), "var": jnp.asarray(wn["var"])}
    print("restored obs normalizer")
  else:
    nrm = {"mean": jnp.zeros((obs_dim,), dtype=jnp.float32), "var": jnp.ones((obs_dim,), dtype=jnp.float32)}
  steps_per_iter = num_envs * unroll
  iters = total_steps // steps_per_iter
  print(f"PPO {env_name}: {iters} iters x {steps_per_iter} steps")
  t0 = time.time()
  ep_rewards = []
  best_r = [-1e9]
  nan_count = [0]
  compile_done = False
  for it in range(iters):
    rng, kr = jax.random.split(rng)
    params, opt, state, mr, bm, bv = train_step(params, opt, state, kr, nrm)
    jax.block_until_ready(mr)
    if not warm:  # continuous online normalization: frozen stats explode under distribution shift
      w = max(1.0 / (it + 2), 0.005)
      nrm = {"mean": (1 - w) * nrm["mean"] + w * bm, "var": (1 - w) * nrm["var"] + w * bv}
    if it % 10 == 0:
      el = time.time() - t0
      done_steps = (it + 1) * steps_per_iter
      print(f"iter {it}: {done_steps/1e6:.2f}M steps, mean step reward {float(mr):.3f}, {done_steps/el:,.0f} trans/s", flush=True)
    if it % 50 == 49:
      import numpy as _np
      pickle.dump({"params": jax.tree.map(_np.asarray, params), "nrm": jax.tree.map(_np.asarray, nrm),
                   "steps": (it + 1) * steps_per_iter},
                  open(f"artifacts/ppo_clean_{outname}.ckpt", "wb"))
      ep_rewards.append((done_steps, float(mr)))
      if float(mr) == float(mr) and float(mr) > best_r[0]:
        best_r[0] = float(mr)
        pickle.dump({"curve": ep_rewards, "params": jax.tree.map(lambda x: np.asarray(x), params), "nrm": jax.tree.map(lambda x: np.asarray(x), nrm)},
                    open(f"artifacts/ppo_clean_{outname}_ckpt.pkl", "wb"))
      if float(mr) != float(mr):
        nan_count[0] += 1
        if nan_count[0] >= 3:
          print("diverged: stopping at NaN, best checkpoint saved", flush=True)
          break
  pickle.dump({"curve": ep_rewards, "params": jax.tree.map(lambda x: np.asarray(x), params)}, open(f"artifacts/ppo_clean_{outname}.pkl", "wb"))
  print("done", ep_rewards[-3:])


if __name__ == "__main__":
  main()
