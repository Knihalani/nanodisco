"""Compact SAC for brax continuous control. Twin critics, target nets, auto alpha."""
from __future__ import annotations
import os, sys, time, pickle
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from brax import envs


def init_net(rng, sizes):
  ps = []
  for a, b in zip(sizes[:-1], sizes[1:]):
    rng, k = jax.random.split(rng)
    w = jax.random.normal(k, (a, b)) * np.sqrt(2.0 / a)
    ps.append({"w": w, "b": jnp.zeros((b,))})
  return ps, rng


def apply_net(ps, x, final=False):
  for p in ps[:-1]:
    x = jax.nn.relu(x @ p["w"] + p["b"])
  return x @ ps[-1]["w"] + ps[-1]["b"]


def main():
  env_name = sys.argv[1] if len(sys.argv) > 1 else "humanoid"
  total_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 5_000_000
  outname = os.environ.get("OUTNAME", env_name)
  num_envs = int(os.environ.get("SAC_ENVS", "256"))
  warmup = int(os.environ.get("SAC_WARMUP", "20000"))
  batch_size = 256
  utd = int(os.environ.get("SAC_UTD", "1"))  # updates per env step
  gamma, tau = 0.99, 0.005
  lr = 3e-4
  hidden = int(os.environ.get("SAC_HIDDEN", "256"))
  buf_size = int(os.environ.get("SAC_BUF", "1000000"))

  env = envs.create(env_name, batch_size=num_envs, backend=os.environ.get("BRAX_BACKEND", "generalized"))
  act_dim = env.action_size
  obs_dim = env.reset(jax.random.PRNGKey(0)).obs.shape[-1]

  rng = jax.random.PRNGKey(0)
  pi_ps, rng = init_net(rng, [obs_dim, hidden, hidden, 2 * act_dim])
  q1_ps, rng = init_net(rng, [obs_dim + act_dim, hidden, hidden, 1])
  q2_ps, rng = init_net(rng, [obs_dim + act_dim, hidden, hidden, 1])
  q1t = jax.tree.map(jnp.array, q1_ps)
  q2t = jax.tree.map(jnp.array, q2_ps)
  log_alpha = jnp.asarray(np.log(0.2), dtype=jnp.float32)
  target_ent = -float(act_dim)
  params = {"pi": pi_ps, "q1": q1_ps, "q2": q2_ps, "log_alpha": log_alpha}
  targets = {"q1": q1t, "q2": q2t}

  def adam_init(p):
    return {"m": jax.tree.map(jnp.zeros_like, p), "v": jax.tree.map(jnp.zeros_like, p), "t": 0}
  def adam(p, g, opt, lr=lr):
    g = jax.tree.map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), g)
    opt = dict(opt); opt["t"] += 1
    opt["m"] = jax.tree.map(lambda m, gg: 0.9 * m + 0.1 * gg, opt["m"], g)
    opt["v"] = jax.tree.map(lambda v, gg: 0.999 * v + 0.001 * gg ** 2, opt["v"], g)
    t = opt["t"]
    p = jax.tree.map(lambda pp, m, v: pp - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8), p, opt["m"], opt["v"])
    return p, opt
  opts = {k: adam_init(params[k]) for k in params}

  LOG2PI = float(np.log(2 * np.pi))
  def pi_forward(p, obs, key):
    out = apply_net(p["pi"], obs)
    mean, log_std = out[..., :act_dim], jnp.clip(out[..., act_dim:], -5.0, 2.0)
    std = jnp.exp(log_std)
    noise = jax.random.normal(key, mean.shape)
    x = mean + std * noise
    a = jnp.tanh(x)
    # tanh-corrected log prob
    logp = (-0.5 * jnp.sum(((x - mean) / std) ** 2, axis=-1)
            - jnp.sum(log_std, axis=-1) - 0.5 * act_dim * LOG2PI)
    corr = jnp.sum(jnp.log(1.0 - a ** 2 + 1e-6), axis=-1)
    return a, logp - corr, mean

  def critic_loss(p, batch, key):
    obs, act, rew, nobs, done = batch
    na, nlogp, _ = pi_forward(p, nobs, key)
    alpha = jnp.exp(p["log_alpha"])
    qn1 = apply_net(targets["q1"], jnp.concatenate([nobs, na], axis=-1))[:, 0]
    qn2 = apply_net(targets["q2"], jnp.concatenate([nobs, na], axis=-1))[:, 0]
    qt = jax.lax.stop_gradient(rew + gamma * (1.0 - done) * (jnp.minimum(qn1, qn2) - alpha * nlogp))
    inp = jnp.concatenate([obs, act], axis=-1)
    q1 = apply_net(p["q1"], inp)[:, 0]
    q2 = apply_net(p["q2"], inp)[:, 0]
    return 0.5 * (jnp.mean((q1 - qt) ** 2) + jnp.mean((q2 - qt) ** 2))

  def actor_loss(p, batch, key):
    obs = batch[0]
    a, logp, _ = pi_forward(p, obs, key)
    alpha = jnp.exp(p["log_alpha"])
    q1 = apply_net(jax.lax.stop_gradient(p["q1"]), jnp.concatenate([obs, a], axis=-1))[:, 0]
    q2 = apply_net(jax.lax.stop_gradient(p["q2"]), jnp.concatenate([obs, a], axis=-1))[:, 0]
    lpi = jnp.mean(alpha * logp - jnp.minimum(q1, q2))
    la = jnp.mean(jax.lax.stop_gradient(logp) + target_ent * jnp.exp(p["log_alpha"])) * 0.0 + \
         -jnp.mean(p["log_alpha"] * jax.lax.stop_gradient(logp + target_ent))
    return lpi, la, jnp.mean(logp)

  # replay buffer (numpy ring)
  buf = {k: np.zeros((buf_size,) + s, dtype=np.float32) for k, s in
         [("obs", (obs_dim,)), ("act", (act_dim,)), ("rew", (1,)), ("nobs", (obs_dim,)), ("done", (1,))]}
  buf_ptr = [0]; buf_len = [0]
  def push(obs, act, rew, nobs, done):
    n = obs.shape[0]
    idx = (buf_ptr[0] + np.arange(n)) % buf_size
    buf["obs"][idx] = obs; buf["act"][idx] = act
    buf["rew"][idx] = rew[:, None]; buf["nobs"][idx] = nobs; buf["done"][idx] = done[:, None]
    buf_ptr[0] = (buf_ptr[0] + n) % buf_size
    buf_len[0] = min(buf_len[0] + n, buf_size)

  def sample(key):
    idx = jax.random.randint(key, (batch_size,), 0, buf_len[0])
    out = tuple(jnp.asarray(buf[k][np.asarray(idx)]) for k in ["obs", "act", "rew", "nobs", "done"])
    return (out[0], out[1], out[2][:, 0], out[3], out[4][:, 0])

  @jax.jit
  def update(params, targets, opts, batch, key):
    k1, k2 = jax.random.split(key)
    gq = jax.grad(critic_loss)(params, batch, k1)
    params["q1"], opts["q1"] = adam(params["q1"], jax.tree.map(lambda x: x, gq["q1"]) if isinstance(gq, dict) and "q1" in gq else gq, opts["q1"])
    return params, targets, opts

  # simpler: separate loss fns per component with explicit grads
  @jax.jit
  def update_all(params, targets, opts, batch, key):
    k1, k2, k3 = jax.random.split(key, 3)
    def closs(q1p, q2p):
      p = dict(params); p["q1"] = q1p; p["q2"] = q2p
      return critic_loss(p, batch, k1)
    g1, g2 = jax.grad(closs, argnums=(0, 1))(params["q1"], params["q2"])
    params["q1"], opts["q1"] = adam(params["q1"], g1, opts["q1"])
    params["q2"], opts["q2"] = adam(params["q2"], g2, opts["q2"])
    def aloss(pip):
      p = dict(params); p["pi"] = pip
      lpi, _, _ = actor_loss(p, batch, k2)
      return lpi
    gp = jax.grad(aloss)(params["pi"])
    params["pi"], opts["pi"] = adam(params["pi"], gp, opts["pi"])
    # alpha
    a, logp, _ = pi_forward(params, batch[0], k3)
    ga = jax.grad(lambda la: -jnp.mean(la * jax.lax.stop_gradient(logp / (jnp.exp(la) + 1e-8) + target_ent)))(params["log_alpha"])
    # simpler standard form: loss_alpha = -mean(log_alpha * (logp + target_ent))
    ga = jax.grad(lambda la: -jnp.mean(la * jax.lax.stop_gradient(logp + target_ent)))(params["log_alpha"])
    params["log_alpha"], opts["log_alpha"] = adam(params["log_alpha"], ga, opts["log_alpha"])
    targets["q1"] = jax.tree.map(lambda t, q: (1 - tau) * t + tau * q, targets["q1"], params["q1"])
    targets["q2"] = jax.tree.map(lambda t, q: (1 - tau) * t + tau * q, targets["q2"], params["q2"])
    return params, targets, opts

  state = env.reset(jax.random.PRNGKey(1))
  t0 = time.time()
  steps = 0
  ep_rew = np.zeros((num_envs,), dtype=np.float32)
  print(f"SAC {env_name}: target {total_steps/1e6:.0f}M steps", flush=True)
  eval_every = int(os.environ.get("SAC_EVAL_EVERY", "250000"))
  next_eval = eval_every
  while steps < total_steps:
    rng, kr = jax.random.split(rng)
    if steps < warmup:
      act = jax.random.uniform(kr, (num_envs, act_dim), minval=-1, maxval=1)
    else:
      def sample_act(st, key):
        obs = st.obs
        a, _, _ = pi_forward(params, obs, key)
        return a
      act = jax.jit(sample_act)(state, kr)
    nstate = env.step(state, act)
    rew = np.asarray(nstate.reward); done = np.asarray(nstate.done, dtype=np.float32)
    push(np.asarray(state.obs), np.asarray(act), rew, np.asarray(nstate.obs), done)
    state = nstate
    steps += num_envs
    ep_rew += rew
    if buf_len[0] > batch_size * 4 and steps >= warmup:
      for _ in range(utd):
        rng, ku = jax.random.split(rng)
        batch = sample(ku)
        params, targets, opts = update_all(params, targets, opts, batch, ku)
    if steps >= next_eval:
      # deterministic eval
      def det_step(s, r):
        out = apply_net(params["pi"], s.obs)
        mean = jnp.tanh(out[..., :act_dim])
        ns = env.step(s, mean)
        return ns, (ns.reward, ns.pipeline_state.qd[0], ns.done)
      s0 = env.reset(jax.random.PRNGKey(999))
      _, eo = jax.jit(lambda s, rs: jax.lax.scan(det_step, s, rs))(s0, jax.random.split(jax.random.PRNGKey(2), 1000))
      er = np.asarray(eo[0]); vx = np.asarray(eo[1]); dn = np.asarray(eo[2])
      el = int(np.argmax(dn > 0.5)) + 1 if (dn > 0.5).any() else 1000
      el_t = time.time() - t0
      print(f"{steps/1e6:.1f}M steps: det eval reward {er[:el].sum():.0f} len {el} speed {vx[:el].mean():.2f} m/s | {steps/el_t:,.0f} trans/s", flush=True)
      pickle.dump({"params": jax.tree.map(np.asarray, params), "steps": steps},
                  open(f"artifacts/sac_{outname}.ckpt", "wb"))
      next_eval += eval_every
  pickle.dump({"params": jax.tree.map(np.asarray, params), "steps": steps},
              open(f"artifacts/sac_{outname}.pkl", "wb"))
  print("SAC done", flush=True)


if __name__ == "__main__":
  main()
