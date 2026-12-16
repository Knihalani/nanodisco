"""Heldout evaluation of discovered update rules.

Exact optimal-policy regret curves (zero-hidden soft/hard plus true greedy modal
episodic regret) across deterministic, stochastic, and reward-noisy finite-MDP
distributions, against tuned REINFORCE and no-learning baselines starting from
the same initial agent.
"""
from __future__ import annotations

import functools
import time
import numpy as np
import jax
import jax.numpy as jnp

from nanodisco import mdps, agent as compact_agent, meta_train
from nanodisco.core import Adam
from nanodisco.meta_train import discounted_returns
from nanodisco.mdp_validate import (zero_hidden_regret_soft_hard, modal_returns,
                                    make_zero_hidden_regret_soft_hard, make_modal_returns)


def make_env(kind, seed, batch=32, num_states=16, num_actions=4, horizon=20, obs_dim=16):
  if kind == "det":
    e = mdps.init(batch, num_states=num_states, num_actions=num_actions, horizon=horizon, obs_dim=obs_dim, seed=seed)
    tr = np.array(e["transition"])
    oh = np.zeros((batch, num_states, num_actions, num_states), dtype=np.float32)
    for b in range(batch):
      for st in range(num_states):
        for a in range(num_actions):
          oh[b, st, a, tr[b, st, a]] = 1.0
    e["transition"] = None
    e["transition_probs"] = jnp.array(oh)
  elif kind == "stoch":
    e = mdps.init_stochastic(batch, num_states=num_states, num_actions=num_actions, horizon=horizon,
                             obs_dim=obs_dim, seed=seed, concentration=2.0, reward_noise=0.0)
  else:
    e = mdps.init_stochastic(batch, num_states=num_states, num_actions=num_actions, horizon=horizon,
                             obs_dim=obs_dim, seed=seed, concentration=2.0, reward_noise=0.3)
  return e


def valvec_fn(env, qtab, vtab, num_actions, hidden):
  # Parameter-independent probe grids, q/v gathers and transition noise are built
  # here, once, outside the inner-training scan; f only evaluates the agent.
  soft_hard = make_zero_hidden_regret_soft_hard(env, qtab, vtab, num_actions, hidden, stride=4)
  modal_fn = make_modal_returns(env, num_actions, hidden)
  v0 = jnp.array(vtab)[:, 0, :]
  def f(p):
    soft, hard = soft_hard(p)
    modal = jnp.mean(v0 - modal_fn(p))
    return jnp.stack([soft, hard, modal])
  return f


def _split_static(d):
  """(traced, static): python scalars/None/str stay compile-time constants (they
  may drive Python control flow, e.g. env["horizon"], rule flags); everything
  else (arrays, nested pytrees) becomes a jit argument."""
  if not isinstance(d, dict):
    return d, ()
  static = tuple(sorted((k, v) for k, v in d.items()
                        if v is None or isinstance(v, (bool, int, float, str))))
  keys = {k for k, _ in static}
  return {k: v for k, v in d.items() if k not in keys}, static


def _join_static(traced, static):
  return dict(traced) | dict(static) if static else traced


@functools.partial(jax.jit, static_argnames=("rule_static", "env_static", "rule_impl", "inner_steps",
                                             "y_cost", "z_cost", "validation_stride", "extra_validation"))
def _eval_discovered_program(rule_params, rule_memory, agent_params, env_arrays, qtab, vtab, inner_lr, seed,
                             *, rule_static, env_static, rule_impl, inner_steps, y_cost, z_cost,
                             validation_stride, extra_validation=()):
  rule_params = _join_static(rule_params, rule_static)
  env = _join_static(env_arrays, env_static)
  num_actions = env["num_actions"]
  hidden = int(agent_params["gru_h"]["w"].shape[0])
  batch = env["batch_size"]

  env_step = mdps.Stepper(env)
  rngs = jax.random.split(jax.random.PRNGKey(42000 + seed), (inner_steps, env["horizon"]))
  es, obs, _, _ = mdps.reset(jax.random.PRNGKey(43000 + seed), env)
  h = compact_agent.initial_state(batch, hidden)
  return meta_train.scan_online_inner_updates_adam_curve_vec(
      agent_params, Adam.init(agent_params), rule_params, rule_memory, env_step, es, obs, h,
      rngs, num_actions, hidden, inner_lr, valvec_fn(env, qtab, vtab, num_actions, hidden),
      val_dim=3, y_cost=y_cost, z_cost=z_cost, inner_backprop=False, rule_impl=rule_impl,
      validation_stride=validation_stride, extra_validation=extra_validation)


def eval_discovered(rule_params, rule_memory, agent_params, env, qtab, vtab,
                    rule_impl, inner_steps=150, inner_lr=1e-2, seed=0, y_cost=0.0, z_cost=0.0):
  """Inner-train from agent_params with the discovered rule; returns (val curve, final carry).

  One module-level jitted program per (shapes, rule_impl, inner_steps, static flags): env
  arrays, qtab/vtab, rule/agent params, inner_lr and seed are arguments, so repeated calls
  over seeds/envs of the same shape reuse the compiled executable instead of re-tracing and
  re-compiling a fresh closure every call (compile was ~60% of an evaluation)."""
  rp, rule_static = _split_static(rule_params)
  env_arrays, env_static = _split_static(env)
  finals, vals = _eval_discovered_program(
      rp, rule_memory, agent_params, env_arrays, jnp.asarray(qtab), jnp.asarray(vtab),
      jnp.float32(inner_lr), jnp.int32(seed), rule_static=rule_static, env_static=env_static,
      rule_impl=rule_impl, inner_steps=int(inner_steps), y_cost=y_cost, z_cost=z_cost,
      validation_stride=10)
  return np.array(vals), finals


@functools.partial(jax.jit, static_argnames=("rule_static", "env_static", "rule_impl", "inner_steps",
                                             "y_cost", "z_cost", "validation_stride", "extra_validation"))
def _eval_discovered_many_program(rule_params, rule_memories, agent_params, env_arrays, qtabs, vtabs, inner_lr,
                                  seeds, *, rule_static, env_static, rule_impl, inner_steps, y_cost, z_cost,
                                  validation_stride, extra_validation=()):
  def one(mem, env_a, q, v, seed):
    return _eval_discovered_program.__wrapped__(
        rule_params, mem, agent_params, env_a, q, v, inner_lr, seed, rule_static=rule_static,
        env_static=env_static, rule_impl=rule_impl, inner_steps=inner_steps, y_cost=y_cost,
        z_cost=z_cost, validation_stride=validation_stride, extra_validation=extra_validation)
  return jax.vmap(one)(rule_memories, env_arrays, qtabs, vtabs, seeds)


def eval_discovered_many(rule_params, rule_memories, agent_params, envs, qtabs, vtabs, rule_impl,
                         inner_steps=150, inner_lr=1e-2, seeds=(0,), y_cost=0.0, z_cost=0.0,
                         extra_validation=()):
  """eval_discovered for several independent runs at once (one vmapped program).

  envs/qtabs/vtabs/rule_memories/seeds are per-run lists; all envs must share structure and
  static fields (same kind, batch, horizon).  Each run is the same computation as a separate
  eval_discovered call (independent agents, memories and RNG); batching only changes float
  summation order.  Many short B32 runs become one wide launch, which is what a GPU needs.
  extra_validation: extra static update indices to score (e.g. (149,) in a K300
  run gives the K150 final score; see scan_online_inner_updates_adam_curve_vec).
  Returns (vals[n_runs, inner_steps, 3], finals with a leading run axis)."""
  split = [_split_static(e) for e in envs]
  env_static = split[0][1]
  if any(st != env_static for _, st in split):
    raise ValueError("eval_discovered_many: envs differ in static fields; group runs by kind/shape")
  stack = lambda xs: jax.tree.map(lambda *a: jnp.stack([jnp.asarray(x) for x in a]), *xs)
  rp, rule_static = _split_static(rule_params)
  finals, vals = _eval_discovered_many_program(
      rp, stack(rule_memories), agent_params, stack([e for e, _ in split]),
      jnp.stack([jnp.asarray(q) for q in qtabs]), jnp.stack([jnp.asarray(v) for v in vtabs]),
      jnp.float32(inner_lr), jnp.asarray(seeds, dtype=jnp.int32), rule_static=rule_static,
      env_static=env_static, rule_impl=rule_impl, inner_steps=int(inner_steps), y_cost=y_cost,
      z_cost=z_cost, validation_stride=10, extra_validation=tuple(int(i) for i in extra_validation))
  return np.array(vals), finals


@functools.partial(jax.jit, static_argnames=("rule_static", "env_static", "rule_impl", "inner_steps",
                                             "y_cost", "z_cost", "validation_stride", "extra_validation"))
def _eval_discovered_grouped_program(rule_params, rule_memories, agent_params, env_arrays, qtabs, vtabs, inner_lr,
                                     seeds, *, rule_static, env_static, rule_impl, inner_steps, y_cost, z_cost,
                                     validation_stride, extra_validation=()):
  def group(xs):
    return _eval_discovered_many_program.__wrapped__(
        rule_params, *xs[:3], xs[3], xs[4], inner_lr, xs[5], rule_static=rule_static, env_static=env_static,
        rule_impl=rule_impl, inner_steps=inner_steps, y_cost=y_cost, z_cost=z_cost,
        validation_stride=validation_stride, extra_validation=extra_validation)
  return jax.lax.map(group, (rule_memories, agent_params, env_arrays, qtabs, vtabs, seeds))


def eval_discovered_grouped(rule_params, rule_memories, agent_params, groups_of_envs, qtabs, vtabs, rule_impl,
                            inner_steps=150, inner_lr=1e-2, seeds=(0,), y_cost=0.0, z_cost=0.0,
                            extra_validation=()):
  """Several eval_discovered_many groups (equal size) in ONE program: groups run one after
  another (lax.map), runs within a group vmapped exactly as eval_discovered_many does, so each
  group's numbers equal its own eval_discovered_many call while compiling once.  Static env
  fields may differ between groups only in reward_noise, which becomes per-run data (a
  0.0 * noise draw adds exactly zero).  rule_memories / qtabs / vtabs / seeds are nested
  [group][run] lists.  Returns vals[n_groups, n_runs, inner_steps, 3]."""
  envs = [dict(e, reward_noise=jnp.float32(e.get("reward_noise", 0.0))) for g in groups_of_envs for e in g]
  split = [_split_static(e) for e in envs]
  env_static = split[0][1]
  if any(st != env_static for _, st in split):
    raise ValueError("eval_discovered_grouped: envs differ in static fields beyond reward_noise")
  G, R = len(groups_of_envs), len(groups_of_envs[0])
  if any(len(g) != R for g in groups_of_envs):
    raise ValueError("eval_discovered_grouped: groups must have equal size")
  stack = lambda xs: jax.tree.map(lambda *a: jnp.stack([jnp.asarray(x) for x in a]), *xs)
  stack2 = lambda nested: stack([stack(g) for g in nested])
  envs_n = [[a for a, _ in split[g * R:(g + 1) * R]] for g in range(G)]
  rp, rule_static = _split_static(rule_params)
  agents = jax.tree.map(lambda a: jnp.broadcast_to(a, (G,) + a.shape), agent_params)
  _, vals = _eval_discovered_grouped_program(
      rp, stack2(rule_memories), agents, stack2(envs_n), stack2(qtabs), stack2(vtabs),
      jnp.float32(inner_lr), jnp.asarray(seeds, dtype=jnp.int32), rule_static=rule_static,
      env_static=env_static, rule_impl=rule_impl, inner_steps=int(inner_steps), y_cost=y_cost,
      z_cost=z_cost, validation_stride=10, extra_validation=tuple(int(i) for i in extra_validation))
  return np.array(vals)


@functools.partial(jax.jit, static_argnames=("rule_static", "env_static", "rule_impl", "inner_steps",
                                             "y_cost", "z_cost", "validation_stride", "extra_validation"))
def _eval_discovered_mapped_program(rule_params, rule_memories, agent_params, env_arrays, qtabs, vtabs, inner_lr,
                                    seeds, *, rule_static, env_static, rule_impl, inner_steps, y_cost, z_cost,
                                    validation_stride, extra_validation=()):
  def one(xs):
    mem, ag, env_a, q, v, seed = xs
    return _eval_discovered_program.__wrapped__(
        rule_params, mem, ag, env_a, q, v, inner_lr, seed, rule_static=rule_static, env_static=env_static,
        rule_impl=rule_impl, inner_steps=inner_steps, y_cost=y_cost, z_cost=z_cost,
        validation_stride=validation_stride, extra_validation=extra_validation)[1]
  return jax.lax.map(one, (rule_memories, agent_params, env_arrays, qtabs, vtabs, seeds))


def eval_discovered_mapped(rule_params, rule_memories, agent_params, envs, qtabs, vtabs, rule_impl,
                           inner_steps=150, inner_lr=1e-2, seeds=(0,), y_cost=0.0, z_cost=0.0,
                           extra_validation=()):
  """Several eval_discovered runs, each with its OWN agent, in one jitted program.

  Runs go one after another (lax.map over the unbatched program), so every run's curve
  is bitwise the separate eval_discovered call's, while compiling once and dispatching
  once.  Envs may differ in static fields only in reward_noise, which becomes per-run
  data (a 0.0 * noise draw adds exactly zero).  extra_validation=(149,) in a K300 run
  scores row 149, which equals the K150 run's final row (prefix-stable rng split).
  All arguments except rule_params are per-run lists.  Returns vals[n_runs, inner_steps, 3]."""
  envs = [dict(e, reward_noise=jnp.float32(e.get("reward_noise", 0.0))) for e in envs]
  split = [_split_static(e) for e in envs]
  env_static = split[0][1]
  if any(st != env_static for _, st in split):
    raise ValueError("eval_discovered_mapped: envs differ in static fields beyond reward_noise")
  stack = lambda xs: jax.tree.map(lambda *a: jnp.stack([jnp.asarray(x) for x in a]), *xs)
  rp, rule_static = _split_static(rule_params)
  vals = _eval_discovered_mapped_program(
      rp, stack(rule_memories), stack(agent_params), stack([a for a, _ in split]), stack(qtabs), stack(vtabs),
      jnp.float32(inner_lr), jnp.asarray(seeds, dtype=jnp.int32), rule_static=rule_static,
      env_static=env_static, rule_impl=rule_impl, inner_steps=int(inner_steps), y_cost=y_cost,
      z_cost=z_cost, validation_stride=10, extra_validation=tuple(int(i) for i in extra_validation))
  return np.array(vals)


@functools.partial(jax.jit, static_argnames=("env_static", "inner_steps"))
def _eval_pg_program(agent_params, env_arrays, qtab, vtab, lr, seed, *, env_static, inner_steps):
  env = _join_static(env_arrays, env_static)
  num_actions = env["num_actions"]
  hidden = int(agent_params["gru_h"]["w"].shape[0])
  batch = env["batch_size"]
  env_step = mdps.Stepper(env)
  es, obs, _, _ = mdps.reset(jax.random.PRNGKey(43000 + seed), env)
  h = compact_agent.initial_state(batch, hidden)
  vf = valvec_fn(env, qtab, vtab, num_actions, hidden)
  val_rows = list(range(0, inner_steps, 10)) + [inner_steps - 1]

  def train_step(carry, inp):
    p, opt, es, obs, h = carry
    rng, i = inp
    ks = jax.random.split(rng, env["horizon"])
    # Same keys as before, drawn before the rollout scan: categorical(k, logits) ==
    # argmax(gumbel(k, (B,A)) + logits), and the env step consumes the same k.
    gumbels = jax.vmap(lambda k: jax.random.gumbel(k, (batch, num_actions), jnp.float32))(ks)
    noise = jax.vmap(env_step.noise)(ks)
    def loss_fn(p):
      def step(c, inp):
        es, obs, h = c
        g_t, n_t = inp
        out, nh = compact_agent.forward(p, h, obs, num_actions)
        act = jnp.argmax(g_t + out["logits"], axis=-1).astype(jnp.int32)
        es2, obs2, r, term = env_step.given_noise(n_t, es, act)
        nh = jnp.where(term[:, None], jnp.zeros_like(nh), nh)
        return (es2, obs2, nh), (out, act, r, term)
      (es2, obs2, h2), traj = jax.lax.scan(step, (es, obs, h), (gumbels, noise))
      outs, acts, r, term = traj
      rets = discounted_returns(r, term)
      logp = jax.nn.log_softmax(outs["logits"], axis=-1)
      chosen = jnp.take_along_axis(logp, acts[..., None], axis=-1)[..., 0]
      adv = rets - jnp.mean(rets)
      adv = adv / (jnp.std(adv) + 1e-6)
      return -jnp.mean(chosen * jax.lax.stop_gradient(adv)), (es2, obs2, h2)
    (loss, (es2, obs2, h2)), g = jax.value_and_grad(loss_fn, has_aux=True)(p)
    p, opt = Adam.update(p, g, opt, lr=lr)
    # validation rows (steps 0,10,20,... and the final step) evaluated inline, instead of
    # stacking every step's parameters and validating the selected rows afterwards
    do_val = functools.reduce(jnp.logical_or, [i == k for k in val_rows])
    val = jax.lax.cond(do_val, vf, lambda q: jnp.full((3,), jnp.nan, jnp.float32), p)
    return (p, opt, es2, obs2, h2), val
  rngs = jax.random.split(jax.random.PRNGKey(42000 + seed), inner_steps)
  carry = (agent_params, Adam.init(agent_params), es, obs, h)
  carry, vals = jax.lax.scan(train_step, carry, (rngs, jnp.arange(inner_steps)))
  return vals[jnp.asarray(val_rows, dtype=jnp.int32)]


def eval_pg(agent_params, env, qtab, vtab, inner_steps=150, lr=1e-2, seed=0):
  """Tuned REINFORCE with advantage normalization from the same initial agent.

  Compiled once per (shapes, inner_steps); env arrays, lr and seed are arguments.
  Validation of the checkpoint rows runs inside the same program (was eager op-by-op)."""
  env_arrays, env_static = _split_static(env)
  return np.array(_eval_pg_program(agent_params, env_arrays, jnp.asarray(qtab), jnp.asarray(vtab),
                                   jnp.float32(lr), jnp.int32(seed), env_static=env_static,
                                   inner_steps=int(inner_steps)))



def greedy_eval_catch(agent_params, env_single, rows=8, hidden=128, episodes=256):
  """Mean greedy return on Catch over fresh episodes."""
  from nanodisco import catch, agent as compact_agent
  keys = jax.random.split(jax.random.PRNGKey(999), episodes)

  def one(k):
    es, obs, _, _ = catch.reset(jax.random.split(k)[0], env_single)
    h = compact_agent.initial_state(1, hidden)

    def step(carry, _):
      es, obs, h = carry
      out, nh = compact_agent.forward(agent_params, h, obs, 3)
      act = jnp.argmax(out["logits"], axis=-1).astype(jnp.int32)
      es2, obs2, r, term = catch.step(None, es, act, env_single)
      nh = jnp.where(term[:, None], jnp.zeros_like(nh), nh)
      return (es2, obs2, nh), (r, term)
    (_, _, _), tr = jax.lax.scan(step, (es, obs, h), jnp.arange(rows))
    return jnp.sum(tr[0])
  return jnp.mean(jax.vmap(one)(keys))
