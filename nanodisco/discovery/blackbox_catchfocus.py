"""Catch-focused strict long-horizon polish with finite-MDP anchor.

Catch competence requires focused pressure: long inner horizons (the instability
only appears late) and strict late-min fitness.  Finite-MDP groups are kept as
an anchor so the breadth quality is not traded away.  Warm-started from a
breadth-trained rule.
"""
from __future__ import annotations

import time
import pickle
import numpy as np
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from nanodisco import mdps, agent as compact_agent, meta_train, catch as catch_mod
from nanodisco.core import Adam
from nanodisco.mdp_validate import zero_hidden_regret_soft_hard, modal_returns
from nanodisco.envgroups import GROUP_CONFIGS, make_group_batch, init_agent_for_group
from nanodisco.discovery.blackbox_cma import HEAD_KEYS
from nanodisco.discovery.objective import curve_fitness

CATCH_K = 150


def catch_greedy_eval(p, hidden, episodes=48):
  keys = jax.random.split(jax.random.PRNGKey(999), episodes)

  def one(k):
    es1, obs1, _, _ = catch_mod.reset(jax.random.split(k)[0],
                                      {"batch_size": 1, "rows": 8, "cols": 8, "num_actions": 3})
    h1 = compact_agent.initial_state(1, hidden)

    def step(carry, _):
      es_c, obs_c, h_c = carry
      out, nh = compact_agent.forward(p, h_c, obs_c, 3)
      act = jnp.argmax(out["logits"], axis=-1).astype(jnp.int32)
      es2, obs2, r, term = catch_mod.step(None, es_c, act,
                                          {"batch_size": 1, "rows": 8, "cols": 8, "num_actions": 3})
      nh = jnp.where(term[:, None], jnp.zeros_like(nh), nh)
      return (es2, obs2, nh), r
    (_, _, _), rr = jax.lax.scan(step, (es1, obs1, h1), jnp.arange(8))
    return jnp.sum(rr)
  return jnp.mean(jax.vmap(one)(keys))


def strict_aggregate(vals, late_mode="legacy", late_points=6):
  # late_mode != "legacy": working late term over validated points (stride 5);
  # the legacy late-min is the NaN fill constant (see objective.curve_fitness).
  if late_mode != "legacy":
    return curve_fitness(vals, late_mode, stride=5, late_points=late_points, fill=-1.0)
  late = vals[-8:]
  finite = jnp.isfinite(late)
  latemin = jnp.min(jnp.where(finite, late, -1.0))
  return 0.25 * jnp.nanmean(vals) + 0.35 * jnp.nanmean(vals[-25:]) + 0.40 * latemin


def cma_catchfocus(rule_impl, base_rule, memconfig,
                   batch=32, pop=20, iters=50, hidden=64, obs_dim=16,
                   anchor_groups=("base16", "chainlike"), scen_per_group=4,
                   inner_steps=50, rotate_every=3,
                   pi_scale_pieces=None, key_scale_groups=4, key_scale_width=16,
                   catch_weight=0.6, time_limit=None, out_path=None, log=True, seed=0,
                   late_mode="legacy"):
  B = batch
  CA = 3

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

  cap = compact_agent.init_params(jax.random.PRNGKey(300 + seed), 64, CA, hidden=64,
                                  latent=8, rank=8, torso=(64,), key_dim=32, key_mode=3)
  crm = rule_impl.initial_memory(12, B, **memconfig)

  def catch_fitness(headv, init_esobs, rngs):
    rp = with_head(headv)
    env = catch_mod.init(B, 8, 8)
    es, obs = init_esobs
    h0 = compact_agent.initial_state(B, 64)
    os0 = Adam.init(cap)

    def env_step(rng, state, action):
      return catch_mod.step(rng, state, action, env)

    def validation_fn(p):
      return catch_greedy_eval(p, 64) - 1.0
    finals, vals = meta_train.scan_online_inner_updates_adam_curve(
        cap, os0, rp, crm, env_step, es, obs, h0, rngs, CA, 64, 1e-2,
        validation_fn, y_cost=0.0, z_cost=0.0, inner_backprop=False,
        rule_impl=rule_impl, validation_stride=5)
    return strict_aggregate(vals, late_mode)

  def catch_popfitness(headvs, init_esobs, rngs):
    return jax.vmap(lambda hh: catch_fitness(hh, init_esobs, rngs))(headvs)

  # MDP anchor groups
  def make_anchor_fitness(gcfg):
    S, A, H = gcfg["num_states"], gcfg["num_actions"], gcfg["horizon"]
    ap = init_agent_for_group(gcfg, seed=100 + seed, hidden=hidden, obs_dim=obs_dim + 1)
    rm = rule_impl.initial_memory(12, 16, **memconfig)
    AB = 16

    def one_fitness(headv, arrays, qtab, vtab, init_obs, rngs):
      rp = with_head(headv)
      es, obs = init_obs
      h0 = compact_agent.initial_state(AB, hidden)
      os0 = Adam.init(ap)
      env = dict(arrays)
      env.update({"batch_size": AB, "num_states": S, "num_actions": A, "horizon": H,
                  "obs_dim": arrays["embed"].shape[-1] + 1, "transition": None})

      env_step = mdps.Stepper(env)  # also exposes noise/given_noise: rollout RNG hoisted out of the scan

      def validation_fn(p):
        soft, hard = zero_hidden_regret_soft_hard(p, env, qtab, vtab, A, hidden, stride=4)
        mr = modal_returns(p, env, A, hidden)
        modal = jnp.mean(jnp.array(vtab)[:, 0, :] - mr) / env["horizon"]
        return -(0.25 * soft + 0.25 * hard + 0.5 * modal)
      finals, vals = meta_train.scan_online_inner_updates_adam_curve(
          ap, os0, rp, rm, env_step, es, obs, h0, rngs, A, hidden, 1e-2,
          validation_fn, y_cost=0.0, z_cost=0.0, inner_backprop=False,
          rule_impl=rule_impl, validation_stride=5)
      return strict_aggregate(vals, late_mode)

    def popfit(headvs, env, qtab, vtab, init_obs, rngs):
      return jax.vmap(lambda hh: jnp.mean(jax.vmap(
          lambda e, q, v, x, r: one_fitness(hh, e, q, v, x, r))(env, qtab, vtab, init_obs, rngs)))(headvs)
    return jax.jit(popfit), gcfg

  gmap = {g["name"]: g for g in GROUP_CONFIGS}
  anchor_fns = {name: make_anchor_fitness(gmap[name]) for name in anchor_groups}

  def make_catch_inputs(sd):
    es, obs, _, _ = catch_mod.reset(jax.random.PRNGKey(sd + 1), catch_mod.init(B, 8, 8))
    return (es, obs), jax.random.split(jax.random.PRNGKey(sd + 2), (CATCH_K, 8))

  def make_anchor_inputs(sd):
    out = {}
    for gi, name in enumerate(anchor_groups):
      arrays, qtab, vtab, init_obs = make_group_batch(sd + 13 * gi, gmap[name], scen_per_group, 16)
      T = gmap[name]["horizon"]
      rngs = jax.random.split(jax.random.PRNGKey(sd + 31 + gi), (scen_per_group, inner_steps, T))
      out[name] = (arrays, qtab, vtab, init_obs, rngs)
    return out

  val_catch = make_catch_inputs(7777)
  val_anchor = make_anchor_inputs(1000)

  def full_popfitness(headvs, catch_inputs, anchor_inputs):
    cf = catch_popfitness(headvs, *catch_inputs)
    af = jnp.zeros_like(cf)
    for name in anchor_groups:
      af = af + anchor_fns[name][0](headvs, *anchor_inputs[name])
    af = af / len(anchor_groups)
    return catch_weight * cf + (1 - catch_weight) * af

  def full_fitness(headv, catch_inputs, anchor_inputs):
    return float(np.mean(full_popfitness(jnp.array(headv)[None, :], catch_inputs, anchor_inputs)))

  popfitness_jit = jax.jit(catch_popfitness)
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
    print("compile catchfocus dim", D, "pop", pop, "catch_weight", catch_weight, flush=True)
    print("initial", full_fitness(jnp.array(mean, dtype=jnp.float32), val_catch, val_anchor), flush=True)

  def snapshot():
    return {"rule": jax.device_get(with_head(mean)), "best_rule": jax.device_get(with_head(bestmean)),
            "initial_rule": jax.device_get(base_rule),
            "config": dict(B=B, HID=hidden), "memconfig": dict(memconfig)}

  for gen in range(iters):
    C = (C + C.T) / 2.0
    eigval, eigvecs = np.linalg.eigh(C); eigval = np.maximum(eigval, 1e-12)
    Dhalf = np.sqrt(eigval)
    z = rng.standard_normal((pop, D)); y = z @ (eigvecs * Dhalf).T
    x = mean + sigma * y
    rotate = gen // rotate_every
    catch_inputs = make_catch_inputs(5000 + rotate * 13)
    anchor_inputs = make_anchor_inputs(200000 + 917 * rotate + seed * 7919)
    fits = np.array(full_popfitness(jnp.array(x, dtype=jnp.float32), catch_inputs, anchor_inputs))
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
    center = full_fitness(jnp.array(mean, dtype=jnp.float32), val_catch, val_anchor)
    hist.append(center)
    elite = full_fitness(jnp.array(x[order[0]], dtype=jnp.float32), val_catch, val_anchor)
    if elite > best:
      best = elite; bestmean = x[order[0]].copy()
    if center > best:
      best = center; bestmean = mean.copy()
    if log and gen in (0, 1, 2, 5, 10, 20, 30, 40, 50, 75):
      print(gen, "center", round(center, 4), "eliteval", round(elite, 4),
            "trainmax", round(float(fits[order[0]]), 4), "meanfit", round(float(np.mean(fits)), 4),
            "sigma", round(sigma, 4), "best", round(best, 4), "elapsed", round(time.time() - t0, 1), flush=True)
    if (gen + 1) % 10 == 0 and out_path:
      pickle.dump(snapshot(), open(out_path, "wb"))
    if time_limit and time.time() - t0 > time_limit:
      break
  if out_path:
    pickle.dump(snapshot(), open(out_path, "wb"))
  return snapshot(), {"hist": hist, "best": best, "seconds": time.time() - t0}
