"""Group-scaled blackbox CMA refinement across heterogeneous environment families.

Extends the strict head-polish machinery to hundreds of structurally diverse
finite MDPs: scenarios are grouped by shape-determining config, each group has
its own freshly initialized agent (deployment semantics: a fresh agent per
environment), and group fitnesses are evaluated sequentially on-device to bound
peak memory.  Fitness is the validated strict anti-collapse objective: a
late-min weighted mean of exact optimal-policy-regret fitness across the inner
training curve.
"""
from __future__ import annotations

import time
import pickle
import numpy as np
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from nanodisco import mdps, agent as compact_agent, meta_train
from nanodisco.core import Adam
from nanodisco.mdp_validate import zero_hidden_regret_soft_hard, modal_returns
from nanodisco.envgroups import GROUP_CONFIGS, make_group_batch, init_agent_for_group
from nanodisco.discovery.blackbox_cma import HEAD_KEYS


def cma_refine_groups(rule_impl, base_rule, memconfig,
                      batch=24, scen_per_group=6, pop=24, iters=80,
                      groups=GROUP_CONFIGS, inner_steps=50, hidden=64, obs_dim=16,
                      rotate_every=3, y_cost=0.0, z_cost=0.0,
                      pi_scale_pieces=None, key_scale_groups=4, key_scale_width=16,
                      time_limit=None, out_path=None, log=True, seed=0):
  B = batch
  HID = hidden
  K = inner_steps

  init_heads = {k: base_rule[k] for k in HEAD_KEYS if k in base_rule}
  init_heads["pi_scale_group"] = jnp.ones((len(pi_scale_pieces),), dtype=jnp.float32)
  init_heads["key_scale_group"] = jnp.ones((key_scale_groups,), dtype=jnp.float32)
  flat0, unflat = ravel_pytree(init_heads)
  D = int(flat0.size)

  def expand_pi_scale(g):
    return jnp.concatenate([jnp.full((n,), g[i], dtype=jnp.float32) for i, n in enumerate(pi_scale_pieces)])

  def with_head(v):
    hd = unflat(jnp.array(v, dtype=jnp.float32))
    pg = hd.pop("pi_scale_group"); kg = hd.pop("key_scale_group")
    return base_rule | hd | {
      "pi_in_scale": expand_pi_scale(pg),
      "key_in_scale": jnp.concatenate([jnp.full((key_scale_width,), kg[i], dtype=jnp.float32) for i in range(key_scale_groups)])}

  agents = {g["name"]: init_agent_for_group(g, seed=100 + seed, hidden=hidden, obs_dim=obs_dim + 1)
            for g in groups}

  def make_group_fitness(gcfg):
    S, A, H = gcfg["num_states"], gcfg["num_actions"], gcfg["horizon"]
    T = H
    ap = agents[gcfg["name"]]
    rm = rule_impl.initial_memory(12, B, **memconfig)

    def one_fitness(headv, arrays, qtab, vtab, init_obs, rngs):
      rp = with_head(headv)
      es, obs = init_obs
      h0 = compact_agent.initial_state(B, HID)
      os0 = Adam.init(ap)
      env = dict(arrays)
      env.update({"batch_size": B, "num_states": S, "num_actions": A, "horizon": H,
                  "obs_dim": arrays["embed"].shape[-1] + 1, "transition": None})

      def env_step(rng, state, action):
        return mdps.step(rng, state, action, env)

      def validation_fn(p):
        soft, hard = zero_hidden_regret_soft_hard(p, env, qtab, vtab, A, HID, stride=4)
        mr = modal_returns(p, env, A, HID)
        modal = jnp.mean(jnp.array(vtab)[:, 0, :] - mr) / env["horizon"]
        return -(0.25 * soft + 0.25 * hard + 0.5 * modal)
      finals, vals = meta_train.scan_online_inner_updates_adam_curve(
          ap, os0, rp, rm, env_step, es, obs, h0, rngs, A, HID, 1e-2,
          validation_fn, y_cost=y_cost, z_cost=z_cost, inner_backprop=False,
          rule_impl=rule_impl, validation_stride=5)
      late = vals[-8:]
      finite = jnp.isfinite(late)
      latemin = jnp.min(jnp.where(finite, late, -1.0))
      return 0.25 * jnp.nanmean(vals) + 0.35 * jnp.nanmean(vals[-25:]) + 0.40 * latemin

    def fitness(headv, env, qtab, vtab, init_obs, rngs):
      return jnp.mean(jax.vmap(lambda e, q, v, x, r: one_fitness(headv, e, q, v, x, r))(env, qtab, vtab, init_obs, rngs))

    def popfitness(headvs, env, qtab, vtab, init_obs, rngs):
      return jax.vmap(lambda hh: fitness(hh, env, qtab, vtab, init_obs, rngs))(headvs)
    return jax.jit(popfitness), jax.jit(fitness), T

  group_fns = {g["name"]: make_group_fitness(g) for g in groups}

  def make_rngs(sd, T):
    return jax.random.split(jax.random.PRNGKey(sd), (scen_per_group, K, T))

  def build_gen_envs(gen):
    rotate = gen // rotate_every
    out = {}
    for gi, g in enumerate(groups):
      arrays, qtab, vtab, init_obs = make_group_batch(
          200000 + 917 * rotate + 13 * gi + seed * 7919, g, scen_per_group, batch)
      T = g["horizon"]
      rngs = jax.random.split(jax.random.PRNGKey(100000 + rotate * 31 + gi), (scen_per_group, K, T))
      out[g["name"]] = (arrays, qtab, vtab, init_obs, rngs)
    return out

  # Fixed validation batches (heldout-ish within-run comparison) for center/elite tracking.
  val_envs = {}
  for gi, g in enumerate(groups):
    arrays, qtab, vtab, init_obs = make_group_batch(1000 + 13 * gi, g, scen_per_group, batch)
    T = g["horizon"]
    rngs = jax.random.split(jax.random.PRNGKey(888 + gi), (scen_per_group, K, T))
    val_envs[g["name"]] = (arrays, qtab, vtab, init_obs, rngs)

  def full_popfitness(headvs, envs):
    total = jnp.zeros((headvs.shape[0],), dtype=jnp.float32)
    for g in groups:
      popfit, _, T = group_fns[g["name"]]
      total = total + popfit(headvs, *envs[g["name"]])
    return total / len(groups)

  def full_fitness(headv, envs):
    total = 0.0
    for g in groups:
      _, fit, T = group_fns[g["name"]]
      total = total + fit(headv, *envs[g["name"]])
    return total / len(groups)

  mean = np.array(flat0, dtype=np.float64); sigma = 0.08; C = np.eye(D)
  mu = pop // 4
  weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); weights = weights / np.sum(weights)
  mueff = 1.0 / np.sum(weights ** 2)
  cc = (4.0 + mueff / D) / (D + 4.0 + 2.0 * mueff / D); cs = (mueff + 2.0) / (D + mueff + 5.0)
  c1 = 2.0 / ((D + 1.3) ** 2 + mueff)
  cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((D + 2.0) ** 2 + mueff))
  ds = 1.0 + 2.0 * max(0.0, np.sqrt((mueff - 1.0) / (D + 1.0)) - 1.0) + cs
  chiN = np.sqrt(D) * (1.0 - 1.0 / (4.0 * D) + 1.0 / (21.0 * D ** 2))
  pc = np.zeros(D); ps = np.zeros(D); rng = np.random.default_rng(123 + seed)
  best = -1e9; bestmean = mean.copy(); hist = []; t0 = time.time()
  if log:
    print("compile groups cma dim", D, "pop", pop, "groups", len(groups),
          "scen/group", scen_per_group, flush=True)
    print("initial", float(full_fitness(jnp.array(mean, dtype=jnp.float32), val_envs)), flush=True)

  def snapshot():
    return {"rule": jax.device_get(with_head(mean)), "best_rule": jax.device_get(with_head(bestmean)),
            "initial_rule": jax.device_get(base_rule), "agents": jax.device_get(agents),
            "config": dict(B=B, K=K, HID=HID, groups=[g["name"] for g in groups]),
            "memconfig": dict(memconfig)}

  for gen in range(iters):
    C = (C + C.T) / 2.0
    eigval, eigvecs = np.linalg.eigh(C); eigval = np.maximum(eigval, 1e-12)
    Dhalf = np.sqrt(eigval)
    z = rng.standard_normal((pop, D)); y = z @ (eigvecs * Dhalf).T
    x = mean + sigma * y
    gen_envs = build_gen_envs(gen)
    fits = np.array(full_popfitness(jnp.array(x, dtype=jnp.float32), gen_envs))
    order = np.argsort(fits)[::-1]; sel = order[:mu]
    yw = np.sum(weights[:, None] * y[sel], axis=0)
    mean = mean + sigma * yw
    invsqrtC = (eigvecs * (1.0 / np.sqrt(eigval))) @ eigvecs.T
    ps = (1.0 - cs) * ps + np.sqrt(cs * (2.0 - cs) * mueff) * (invsqrtC @ yw)
    hs = (np.linalg.norm(ps) / np.sqrt(1.0 - (1.0 - cs) ** (2 * (gen + 1))) / chiN) < (1.4 + 2.0 / (D + 1))
    pc = (1.0 - cc) * pc + (np.sqrt(cc * (2.0 - cc) * mueff) * yw if hs else 0.0)
    artmp = y[sel]
    C = (1.0 - c1 - cmu * np.sum(weights)) * C + c1 * np.outer(pc, pc) + cmu * (artmp.T @ (weights[:, None] * artmp))
    sigma *= np.exp((cs / ds) * (np.linalg.norm(ps) / chiN - 1.0)); sigma = float(np.clip(sigma, 1e-3, 1.0))
    center = float(full_fitness(jnp.array(mean, dtype=jnp.float32), val_envs))
    hist.append(center)
    elite = float(full_fitness(jnp.array(x[order[0]], dtype=jnp.float32), val_envs))
    if elite > best:
      best = elite; bestmean = x[order[0]].copy()
    if center > best:
      best = center; bestmean = mean.copy()
    if log and gen in (0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200):
      print(gen, "center", round(center, 4), "eliteval", round(elite, 4),
            "trainmax", round(float(fits[order[0]]), 4),
            "meanfit", round(float(np.mean(fits)), 4), "sigma", round(sigma, 4),
            "best", round(best, 4), "elapsed", round(time.time() - t0, 1), flush=True)
    if (gen + 1) % 20 == 0 and out_path:
      pickle.dump(snapshot(), open(out_path, "wb"))
    if time_limit and time.time() - t0 > time_limit:
      break
  if out_path:
    pickle.dump(snapshot(), open(out_path, "wb"))
  return snapshot(), {"hist": hist, "best": best, "seconds": time.time() - t0}
