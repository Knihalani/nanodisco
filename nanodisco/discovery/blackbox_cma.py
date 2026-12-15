"""Black-box CMA refinement of a bootstrapped update rule.

Stage 2 of the NanoDisco discovery pipeline.  Only a small head of the rule is
refined (output projections, inverse temperatures, memory decay/scales), with
deployment-faithful fitness: exact optimal-policy regret of the inner-learned
agent on rotating procedural finite-MDP distributions, optionally mixed across
deterministic, stochastic, and reward-noisy environments.  The inner loop runs
entirely on-device; nothing is hand-written into the produced rule.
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

from nanodisco.mdp_validate import zero_hidden_regret_soft_hard, modal_returns, make_zero_hidden_regret_soft_hard, make_modal_returns
from nanodisco.discovery import lineage
from nanodisco.discovery.objective import curve_fitness

HEAD_KEYS = ("pi_out", "pi_gain", "lr_scale", "pi_mem", "assoc_temp", "assoc_decay", "write_gate")


def make_envbatch(seed, batch, num_states, num_actions, horizon, obs_dim, scen, mixed=False):
  """Scenario batch; mixed=True unifies deterministic envs as one-hot transition_probs
  and includes stochastic and reward-noisy envs."""
  env_list = []
  for i in range(scen):
    kind = i % 4 if mixed else 0
    if kind == 0:
      e = mdps.init(batch, num_states=num_states, num_actions=num_actions,
                    horizon=horizon, obs_dim=obs_dim, seed=int(seed + i))
      if mixed:
        tr = np.array(e["transition"])
        oh = np.zeros((batch, num_states, num_actions, num_states), dtype=np.float32)
        np.put_along_axis(oh, tr.reshape(batch, num_states, num_actions, 1).astype(np.int64), 1.0, axis=-1)
        e["transition"] = None
        e["transition_probs"] = jnp.array(oh)
    elif kind == 1:
      e = mdps.init_stochastic(batch, num_states=num_states, num_actions=num_actions,
                               horizon=horizon, obs_dim=obs_dim, seed=int(seed + i),
                               concentration=2.0, reward_noise=0.0)
    elif kind == 2:
      e = mdps.init_stochastic(batch, num_states=num_states, num_actions=num_actions,
                               horizon=horizon, obs_dim=obs_dim, seed=int(seed + i),
                               concentration=2.0, reward_noise=0.3)
    else:
      e = mdps.init_stochastic(batch, num_states=num_states, num_actions=num_actions,
                               horizon=horizon, obs_dim=obs_dim, seed=int(seed + i),
                               concentration=1.0, reward_noise=0.15, reward_density=0.06)
    env_list.append(e)
  if mixed:
    arrays = {"transition_probs": jnp.stack([e["transition_probs"] for e in env_list]),
              "reward": jnp.stack([e["reward"] for e in env_list]),
              "embed": jnp.stack([e["embed"] for e in env_list]),
              "reward_noise": jnp.array([e["reward_noise"] for e in env_list], dtype=jnp.float32)}
  else:
    arrays = {k: jnp.stack([e[k] for e in env_list]) for k in ("transition", "reward", "embed")}
  qv = [mdps.q_tables(e) for e in env_list]  # once per env (was computed twice)
  qtab = jnp.stack([jnp.array(q) for q, _ in qv])
  vtab = jnp.stack([jnp.array(v) for _, v in qv])
  return arrays, qtab, vtab, env_list


def make_scenarios(seed, env_list):
  keys = jax.random.split(jax.random.PRNGKey(seed), len(env_list))
  lst = [mdps.reset(keys[i], env_list[i])[:2] for i in range(len(env_list))]
  return (jnp.stack([x[0] for x in lst]), jnp.stack([x[1] for x in lst]))


def cma_refine(rule_impl, base_rule, agent_params, memconfig,
               batch=32, num_states=16, num_actions=4, horizon=20, obs_dim=16,
               hidden=64, inner_steps=50, scen=8, pop=32, iters=160,
               mixed=False, pi_scale_pieces=None, key_scale_groups=4, key_scale_width=16,
               y_cost=0.0, z_cost=0.0, strict=True,
               time_limit=None, out_path=None, log=True, exact_engine=True,
               snapshot_meta=None, parent_info=None, late_mode="legacy", late_points=6):
  """CMA-ES refinement of the rule head.  Returns (result_dict, history).

  exact_engine=True passes the base rule/agent/memory as jit arguments
  (cache-stable programs); values the original programs saw as compile-time
  constants are then not constant-folded, a rounding-level change in general.
  exact_engine=False closes over them as before and is bitwise to the
  pre-engine code.

  late_mode != "legacy" replaces the strict late-min term (a NaN-fill constant at
  validation_stride 5) with a working statistic; see objective.curve_fitness.

  snapshot_meta (S3-2, default None -> env ND_SNAPSHOT_META, off): add a provenance
  "meta" dict to every snapshot; host-side only, trajectory unchanged."""
  _call_args = dict(locals())
  _meta0 = None
  if lineage.snapshot_meta_enabled(snapshot_meta):
    _meta0 = lineage.start_meta("blackbox_cma.cma_refine", _call_args, rule_impl=rule_impl,
                                head_keys=HEAD_KEYS, parent_info=parent_info, base_rule=base_rule)
  B, T, S, A, H, HID, K = batch, horizon, num_states, num_actions, horizon, hidden, inner_steps
  rm = rule_impl.initial_memory(12, B, **memconfig)

  init_heads = {k: base_rule[k] for k in HEAD_KEYS if k in base_rule}
  def _init_group_scales(arr, pieces):
    if arr is None:
      return jnp.ones((len(pieces),), dtype=jnp.float32)
    a = jnp.asarray(arr, dtype=jnp.float32).reshape(-1)
    if int(a.size) != int(sum(pieces)):
      return jnp.ones((len(pieces),), dtype=jnp.float32)
    vals, ofs = [], 0
    for n in pieces:
      sl = a[ofs:ofs + n]
      vals.append(sl[0] if jnp.all(sl == sl[0]) else jnp.mean(sl))
      ofs += n
    return jnp.stack(vals).astype(jnp.float32)

  init_heads["pi_scale_group"] = _init_group_scales(base_rule.get("pi_in_scale"), pi_scale_pieces)
  init_heads["key_scale_group"] = _init_group_scales(base_rule.get("key_in_scale"), [key_scale_width] * key_scale_groups)
  flat0, unflat = ravel_pytree(init_heads)
  D = int(flat0.size)

  def expand_pi_scale(g):
    return jnp.concatenate([jnp.full((n,), g[i], dtype=jnp.float32) for i, n in enumerate(pi_scale_pieces)])

  # Run-specific arrays (base rule, agent, inner memory) are jit ARGUMENTS, not
  # captured constants, so the compiled programs are persistent-cache-stable
  # across artifacts/runs (small captured constants are embedded in the HLO).
  _static = (bool, int, float, str, type(None))
  base_static = {k: v for k, v in base_rule.items() if isinstance(v, _static)}
  if hasattr(rule_impl, "ce_rule_static"):
    # this loop never builds CE memory: a child of a CE parent is marked CE-free
    base_static = rule_impl.ce_rule_static(base_static, base_rule, False)
  consts = {"rule": {k: v for k, v in base_rule.items() if not isinstance(v, _static)},
            "ap": agent_params, "rm": rm}

  def with_head(v, c=consts):
    hd = unflat(jnp.array(v, dtype=jnp.float32))
    pg = hd.pop("pi_scale_group"); kg = hd.pop("key_scale_group")
    return c["rule"] | base_static | hd | {
      "pi_in_scale": expand_pi_scale(pg),
      "key_in_scale": jnp.concatenate([jnp.full((key_scale_width,), kg[i], dtype=jnp.float32) for i in range(key_scale_groups)])}

  def one_fitness(headv, c, arrays, qtab, vtab, init_obs, rngs):
    rp = with_head(headv, c)
    agent_params, rm = c["ap"], c["rm"]
    es, obs = init_obs
    h0 = compact_agent.initial_state(B, HID)
    os0 = Adam.init(agent_params)
    env = dict(arrays)
    env.update({"batch_size": B, "num_states": S, "num_actions": A, "horizon": H,
                "obs_dim": arrays["embed"].shape[-1] + 1})
    if mixed:
      env["transition"] = None
    else:
      env["transition_probs"] = None; env["reward_noise"] = 0.0

    env_step = mdps.Stepper(env)  # also exposes noise/given_noise: rollout RNG hoisted out of the scan

    _soft_hard = make_zero_hidden_regret_soft_hard(env, qtab, vtab, A, HID, stride=4)
    _modal_returns = make_modal_returns(env, A, HID)

    def validation_fn(p):
      soft, hard = _soft_hard(p)
      mr = _modal_returns(p)
      modal = jnp.mean(jnp.array(vtab)[:, 0, :] - mr) / env["horizon"]
      return -(0.25 * soft + 0.25 * hard + 0.5 * modal)
    finals, vals = meta_train.scan_online_inner_updates_adam_curve(
        agent_params, os0, rp, rm, env_step, es, obs, h0, rngs, A, HID, 1e-2,
        validation_fn, y_cost=y_cost, z_cost=z_cost, inner_backprop=False,
        rule_impl=rule_impl, validation_stride=5)
    if strict and late_mode != "legacy":
      return curve_fitness(vals, late_mode, stride=5, late_points=late_points, fill=-1.0)
    if strict:
      late = vals[-8:]
      finite = jnp.isfinite(late)
      latemin = jnp.min(jnp.where(finite, late, -1.0))
      return 0.25 * jnp.nanmean(vals) + 0.35 * jnp.nanmean(vals[-25:]) + 0.40 * latemin
    return 0.45 * jnp.nanmean(vals) + 0.35 * jnp.nanmean(vals[-25:]) + 0.20 * vals[-1]

  def fitness_c(headv, c, env, qtab, vtab, init_obs, rngs):
    return jnp.mean(jax.vmap(lambda e, q, v, x, r: one_fitness(headv, c, e, q, v, x, r))(env, qtab, vtab, init_obs, rngs))

  def popfitness_c(headvs, c, env, qtab, vtab, init_obs, rngs):
    return jax.vmap(lambda h: fitness_c(h, c, env, qtab, vtab, init_obs, rngs))(headvs)
  if exact_engine:
    _popfitness, _fitness = jax.jit(popfitness_c), jax.jit(fitness_c)

    def popfitness(headvs, *data):
      return _popfitness(headvs, consts, *data)

    def fitness(headv, *data):
      return _fitness(headv, consts, *data)
  else:  # legacy: consts closed over (compile-time constants), as pre-engine
    popfitness = jax.jit(lambda headvs, *data: popfitness_c(headvs, consts, *data))
    fitness = jax.jit(lambda headv, *data: fitness_c(headv, consts, *data))

  def make_rngs(seed):
    return jax.random.split(jax.random.PRNGKey(seed), (scen, K, T))

  envc, qc, vc, envclist = make_envbatch(1000, B, S, A, H, obs_dim, scen, mixed=mixed)
  esobs = make_scenarios(777, envclist); rngs0 = make_rngs(888)

  mean = np.array(flat0, dtype=np.float64); sigma = 0.2; C = np.eye(D)
  mu = pop // 4
  weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); weights = weights / np.sum(weights)
  mueff = 1.0 / np.sum(weights ** 2)
  cc = (4.0 + mueff / D) / (D + 4.0 + 2.0 * mueff / D); cs = (mueff + 2.0) / (D + mueff + 5.0)
  c1 = 2.0 / ((D + 1.3) ** 2 + mueff)
  cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((D + 2.0) ** 2 + mueff))
  ds = 1.0 + 2.0 * max(0.0, np.sqrt((mueff - 1.0) / (D + 1.0)) - 1.0) + cs
  chiN = np.sqrt(D) * (1.0 - 1.0 / (4.0 * D) + 1.0 / (21.0 * D ** 2))
  pc = np.zeros(D); ps = np.zeros(D); rng = np.random.default_rng(123)
  best = -1e9; bestmean = mean.copy(); hist = []; t0 = time.time()
  if log:
    print("compile cma dim", D, "pop", pop, "scen", scen, "mixed", mixed,
          "initial", float(fitness(jnp.array(mean, dtype=jnp.float32), envc, qc, vc, esobs, rngs0)), flush=True)

  def snapshot(final=False):
    snap = {"rule": jax.device_get(with_head(mean)), "best_rule": jax.device_get(with_head(bestmean)),
            "initial_rule": jax.device_get(base_rule), "agent": jax.device_get(agent_params),
            "config": dict(B=B, T=T, A=A, HID=HID), "memconfig": dict(memconfig)}
    if _meta0 is not None:
      snap["meta"] = lineage.snapshot_meta(_meta0, len(hist), hist, best, snap["rule"], time.time() - t0, final)
    return snap

  for gen in range(iters):
    C = (C + C.T) / 2.0
    eigval, eigvecs = np.linalg.eigh(C); eigval = np.maximum(eigval, 1e-12)
    Dhalf = np.sqrt(eigval)
    z = rng.standard_normal((pop, D)); y = z @ (eigvecs * Dhalf).T
    x = mean + sigma * y
    rotate = gen // 4
    envtr, qtr, vtr, envlist = make_envbatch(200000 + 17 * rotate, B, S, A, H, obs_dim, scen, mixed=mixed)
    rngs_gen = make_rngs(100000 + rotate)
    esobs_gen = make_scenarios(300000 + rotate, envlist)
    fits = np.array(popfitness(jnp.array(x, dtype=jnp.float32), envtr, qtr, vtr, esobs_gen, rngs_gen))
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
    center = float(fitness(jnp.array(mean, dtype=jnp.float32), envc, qc, vc, esobs, rngs0))
    hist.append(center)
    elite = float(fitness(jnp.array(x[order[0]], dtype=jnp.float32), envc, qc, vc, esobs, rngs0))
    if elite > best:
      best = elite; bestmean = x[order[0]].copy()
    if center > best:
      best = center; bestmean = mean.copy()
    if log and gen in (0, 1, 2, 5, 10, 20, 50, 100, 200, 300, 499):
      print(gen, "center", center, "eliteval", elite, "trainmax", float(fits[order[0]]),
            "meanfit", float(np.mean(fits)), "sigma", sigma, "best", best, "elapsed", time.time() - t0, flush=True)
    if (gen + 1) % 50 == 0 and out_path:
      pickle.dump(snapshot(), open(out_path, "wb"))
    if time_limit and time.time() - t0 > time_limit:
      break
  if out_path:
    pickle.dump(snapshot(final=True), open(out_path, "wb"))
  return snapshot(final=True), {"hist": hist, "best": best, "seconds": time.time() - t0}
