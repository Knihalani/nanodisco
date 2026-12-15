"""Supervised target-formation bootstrap v3: adds cspin rotation-control family.



The memory-inference chain (writes -> retrieval -> pi targets) is a perception
system: on procedural tasks the true probe values are computable, so target
formation can be trained directly instead of only through the long, noisy
inner-loop meta-gradient.  This breaks the neutralization trap (where the rule
minimizes post-inner regret by suppressing learning rather than improving
targets).  The algorithm remains fully learned -- this is meta-training with
privileged information, the continuous analog of DiscoRL's exact-return meta
objective.  BPTT polish follows afterwards.

Usage: python bench/cont_sup.py [iters] [batch] [episodes]
"""
from __future__ import annotations

import sys
import time
import pickle

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import contmdps, agent_cont, rule_cont
from nanodisco.core import Adam
from nanodisco.compilecache import enable as enable_compile_cache

HIDDEN, LATENT, KEY_DIM, VALUE_DIM, SLOTS, MEMVEC, NUM_PROBES, HORIZON = 96, 8, 32, 64, 128, 12, 16, 20


def make_objective(env, batch, episodes):
  act_d, obs_dim = env["act_dim"], env["obs_dim"]
  kind = env.get("kind", "cbanditd")
  centers = env["centers"][:, 0, :] if "centers" in env else None
  target_fn = env.get("target_fn", None)
  latents = env.get("latents", None)
  use_latent = env.get("use_latent", False)

  def loss_fn(rparams, rng):
    rng, k1, kr = jax.random.split(rng, 3)
    aparams = agent_cont.init_params(k1, obs_dim, act_d, num_probes=NUM_PROBES,
                                     hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
    memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
    env_state, obs = env["reset"](kr)
    astate = agent_cont.initial_state(batch, HIDDEN)

    def episode(mem_esoh, ep_key):
      mem, es, o, hh = mem_esoh
      def rollout_step(scan_carry, step_rng):
        esx, ox, hhx, memx = scan_carry
        out_t, new_h = agent_cont.forward(aparams, hhx, ox, act_d)
        act_rng, env_rng = jax.random.split(step_rng)
        action = agent_cont.sample_action(aparams, out_t, act_rng)
        nes, nobs, rew, term = env["step"](env_rng, esx, action)
        obs_e = ox[None]
        outs_e = jax.tree.map(lambda x: x[None], out_t)
        tk = jax.vmap(jax.vmap(agent_cont.encode_taken_key, in_axes=(None, 0, 0, 0)), in_axes=(None, 0, 0, 0))(
            aparams, outs_e["state_key"], outs_e["base_key"], action[None])
        mo, new_mem = rule_cont.apply_rule(rparams, memx, outs_e, action[None], rew[None], term[None], taken_keys=tk)
        return (nes, nobs, new_h, new_mem), (mo, out_t, ox)
      vr = jax.random.split(ep_key, HORIZON)
      (nes, nobs, nh, nmem), (mos, outs, oxs) = jax.lax.scan(rollout_step, (es, o, hh, mem), vr)
      return (nmem, nes, nobs, nh), (mos, outs, oxs)

    # warm up memory OUTSIDE the gradient tape: retrieval over empty memory is
    # numerically degenerate in backward (inf x 0 in mul), which otherwise
    # poisons every gradient in the chain.
    warm_keys = jax.random.split(jax.random.PRNGKey(99), 2)
    (memory, env_state, obs, astate), _ = jax.lax.scan(
        episode, (memory, env_state, obs, astate), warm_keys)
    memory = jax.tree.map(jax.lax.stop_gradient, memory)
    keys = jax.random.split(rng, episodes)
    (_, _, _, _), (mos, outs, oxs) = jax.lax.scan(episode, (memory, env_state, obs, astate), keys)
    # mos["pi"]: (E, T, 1, B, P); outs["probes"]: (E, T, B, P, act)
    pi = mos["pi"][:, :, 0]  # (E,T,B,P)
    probes = outs["probes"]
    if kind == "cspin":
      # immediate-reward probe values from analytic one-step dynamics
      th = oxs[..., 0] * 0.0  # theta not directly in obs; reconstruct from sin/cos
      sinth, costh, thd02 = oxs[..., 0], oxs[..., 1], oxs[..., 2]
      th = jnp.arctan2(sinth, costh)
      thd = thd02 / 0.2
      inertia, damping, gravity, direction, max_torque = [c[None, None, :, None] for c in env["spincoef"]]
      dt = 0.05
      pa = jnp.clip(probes[..., 0], -1.0, 1.0) * max_torque
      acc = (pa - damping * thd[:, :, :, None] - gravity * jnp.sin(th)[:, :, :, None]) / inertia
      thd_n = jnp.clip(thd[:, :, :, None] + acc * dt, -15.0, 15.0)
      prog = direction * thd_n * dt
      true_val = 0.3 * prog - 0.005 * probes[..., 0] ** 2
    elif kind in ("ctrack", "cmemory"):
      # exact state-dependent values: immediate tracking reward of each probe.
      # obs layout for ctrack/cmemory: [state(12), latent(L), phase(1)]
      states12 = oxs[..., :12]
      lat = latents if use_latent else None
      # target_fn(state, lat) is vmappable over batch; scan adds E,T leading dims
      def tf_apply(s2):
        return target_fn(s2, lat)
      tgt = jax.vmap(jax.vmap(tf_apply))(states12)  # (E,T,B,A)
      d2 = jnp.sum((probes - tgt[:, :, :, None, :]) ** 2, axis=-1)
      true_val = 1.0 - d2 / act_d
    else:
      d2 = jnp.sum((probes - centers[None, None, :, None, :]) ** 2, axis=-1)
      true_val = 1.0 - d2 / act_d  # (E,T,B,P)
    # supervised: pi should be a centered, scaled version of true values.
    # compare in correlation-friendly normalized space: z-score both over P.
    pi_c = pi - jnp.mean(pi, axis=-1, keepdims=True)
    tv_c = true_val - jnp.mean(true_val, axis=-1, keepdims=True)
    # scale-invariant target matching without unstable divisions: normalize the
    # true values once (they are constant-scale), and divide pi by its own
    # stop-gradiented rms -- direction-correct gradients, no explosion path.
    pi_n = pi_c / (jax.lax.stop_gradient(jnp.sqrt(jnp.mean(pi_c ** 2, axis=-1, keepdims=True))) + 1e-2)
    tv_n = tv_c / (jnp.sqrt(jnp.mean(tv_c ** 2, axis=-1, keepdims=True)) + 1e-4)
    # weight later episodes more (memory filled)
    ep_w = jnp.linspace(0.5, 1.5, episodes)[:, None, None]
    loss = jnp.mean(ep_w * jnp.mean((pi_n - tv_n) ** 2, axis=-1))
    return loss

  return loss_fn


def main():
  enable_compile_cache()
  iters = int(sys.argv[1]) if len(sys.argv) > 1 else 400
  batch = int(sys.argv[2]) if len(sys.argv) > 2 else 48
  episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 6
  meta_lr = 2e-4

  envs = [contmdps.make_env("cbanditd", batch, horizon=HORIZON, act_dim=4, seed=0),
          contmdps.make_env("ctrack", batch, horizon=HORIZON, act_dim=4, seed=1),
          contmdps.make_env("cmemory", batch, horizon=HORIZON, act_dim=4, seed=2),
          contmdps.make_env("cspin", batch, horizon=HORIZON, seed=3)]
  import os as _os2
  _base = "artifacts/contbptt_final.pkl"
  art = pickle.load(open(_base, "rb"))
  base_rule = dict(art["rule"])
  if "kernel_tau" not in base_rule:
    base_rule["kernel_tau"] = jnp.asarray(-1.2, dtype=jnp.float32)
  if "ground_gain" not in base_rule:
    base_rule["ground_gain"] = jnp.asarray(8.0, dtype=jnp.float32)
  for fk in ("_contrast_dir", "_dirscale"):
    if fk in base_rule:
      base_rule[fk] = jnp.asarray(base_rule[fk], dtype=jnp.float32)

  objs = [jax.jit(jax.value_and_grad(make_objective(e, batch, episodes))) for e in envs]
  opt = Adam.init(base_rule)
  rparams = base_rule
  best_loss = 1e9
  for it in range(iters):
    t0 = time.time()
    rng = jax.random.PRNGKey(3)  # CRN: fixed noise -> deterministic loss surface, no noise-walk
    tot = 0.0
    tgrad = None
    weights = [1.0, 2.0, 2.0, 2.0]
    wsum = sum(weights)
    for obj, w in zip(objs, weights):
      loss, g = obj(rparams, rng)
      tot += float(loss) * w / wsum
      gw = jax.tree.map(lambda x: x * w, g)
      tgrad = gw if tgrad is None else jax.tree.map(lambda a, b: a + b, tgrad, gw)
    tgrad = jax.tree.map(lambda x: x / wsum, tgrad)
    # global-norm clip: the unrolled memory chain is long and grad explosions
    # otherwise NaN the run within tens of iters
    # backward through the memory chain produces sparse NaN/inf gradients even
    # at init (sqrt/log derivs at exact zeros in empty memory); sanitize them.
    tgrad = jax.tree.map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0) if isinstance(x, jnp.ndarray) else x, tgrad)
    gnorm = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(tgrad) if isinstance(x, jnp.ndarray)))
    scale = jnp.minimum(1.0, 5.0 / (gnorm + 1e-9))
    tgrad = jax.tree.map(lambda x: x * scale, tgrad)
    rparams, opt = Adam.update(rparams, tgrad, opt, lr=meta_lr)
    if it % 5 == 0 or it == iters - 1:
      print(f"iter {it}: sup loss {tot:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if tot < best_loss:
      best_loss = tot
      pickle.dump({"rule": rparams, "sup_loss": tot, "iter": it}, open("artifacts/contsup5_best.pkl", "wb"))
  pickle.dump({"rule": rparams}, open("artifacts/contsup5_final.pkl", "wb"))
  print("done")


if __name__ == "__main__":
  main()
