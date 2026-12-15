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
from nanodisco.mdp_validate import zero_hidden_regret_soft_hard, modal_returns, make_zero_hidden_regret_soft_hard, make_modal_returns
from nanodisco.envgroups import GROUP_CONFIGS, make_group_batch, init_agent_for_group
from nanodisco.discovery.blackbox_cma import HEAD_KEYS
from nanodisco.discovery import lineage


def cma_refine_groups(rule_impl, base_rule, memconfig,
                      batch=24, scen_per_group=6, pop=24, iters=80,
                      groups=GROUP_CONFIGS, inner_steps=50, hidden=64, obs_dim=16,
                      rotate_every=3, y_cost=0.0, z_cost=0.0, include_catch=False,
                      pi_scale_pieces=None, key_scale_groups=4, key_scale_width=16,
                      time_limit=None, out_path=None, log=True, seed=0,
                      adversarial=False, adv_eta=1.0, qrefine_subspace_dim=0,
                      core_subspace_dim=0, core_scale=0.3, pixel_envs=(), pixel_inner_steps=60,
                      families=None, train_keys=None, core_keys_subset=None, trace=None,
                      exact_engine=True, batch_val_evals=False, snapshot_meta=None, parent_info=None):
  # adversarial: instead of uniform averaging across groups/families, weight
  # each group's fitness contribution inversely to the current rule's
  # validation performance on it (EMA-tracked, softmax temperature adv_eta).
  # Selection pressure is thereby concentrated where the rule is weakest --
  # a curriculum generated adversarially by the rule's own failures.  Group
  # fitnesses are already separate jit calls, so weighting happens host-side
  # with no extra compilation.
  #
  # exact_engine (fast generation engine, default on).  NOT bitwise in general:
  # its programs read the base rule/agents/memory/projections as runtime
  # arguments, so values the original programs saw as compile-time constants
  # (untrained HEAD_KEYS when train_keys is a subset; core0/Pc with
  # core_subspace_dim) are no longer constant-folded.  That is a rounding-level
  # change (popfits ~1e-7..1e-4 relative on 2-generation train_keys-subset
  # runs).  With train_keys=None and no core subspace the trajectory is bitwise
  # identical to the pre-engine code.  exact_engine=False is the legacy path
  # (closed-over constants, trainables-only head vector, no reuse, one host sync
  # per term) and reproduces pre-engine runs bitwise in every configuration.
  #  - the adversarial weights reuse the previous generation's center
  #    validation eval of the same mean instead of recomputing it;
  #  - programs are compile-cache-stable across phases/waves/seeds: the base
  #    rule, group agents, inner memory and subspace projections are jit
  #    ARGUMENTS (captured constants <=1KB are otherwise embedded in the HLO,
  #    so every new artifact/seed missed the persistent cache), and the head
  #    vector the programs see is a fixed superset (all HEAD_KEYS of the base
  #    rule + this phase's trainables) whose untrained entries are filled
  #    host-side with base values, so phases with different train_keys share
  #    programs.  CMA itself still runs in the D-dim trainable space;
  #  - per-group programs are dispatched asynchronously and fetched with one
  #    host sync per evaluation instead of one per group.
  # batch_val_evals (rounding-level change, default off): evaluate center and
  # elite on the validation set as one 2-member population call per group.
  # snapshot_meta (provenance, S3-2; default None -> env ND_SNAPSHOT_META, off):
  # add a "meta" dict to every snapshot (module flags, ND_* env, kwargs, seed,
  # git commit, versions, parent {path, sha256, gate_verdict} from parent_info,
  # timestamps, hist).  Host-side only; the CMA trajectory is unchanged.
  _call_args = dict(locals())  # before any local binding: call arguments only
  from nanodisco import compilecache as _cc
  _cc.enable_if_unset()  # waves recompile ~16 large programs per phase/restart
  B = batch
  HID = hidden
  K = inner_steps

  keys_to_train = set(train_keys) if train_keys is not None else set(HEAD_KEYS)
  _meta0 = None
  if lineage.snapshot_meta_enabled(snapshot_meta):
    _meta0 = lineage.start_meta("blackbox_groups.cma_refine_groups", _call_args, rule_impl=rule_impl,
                                head_keys=HEAD_KEYS, parent_info=parent_info, base_rule=base_rule)
    _meta0["keys_to_train"] = sorted(keys_to_train)
  # scalar trainables that may be absent from the base artifact: zero-init means
  # z=0 reproduces the base rule exactly, so adding them to a phase is risk-free.
  SCALAR_DEFAULTS = {"nov_gain": 0.0}
  init_heads = {k: base_rule[k] for k in HEAD_KEYS if k in base_rule and k in keys_to_train}
  for k in keys_to_train:
    if k not in init_heads and k in base_rule:
      init_heads[k] = base_rule[k]
    elif k not in init_heads and k in SCALAR_DEFAULTS:
      init_heads[k] = jnp.float32(SCALAR_DEFAULTS[k])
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
  # Optional random-subspace search over the iterative-refinement readout
  # module.  Full qrefine is far too high-dimensional for black-box search
  # (thousands of params), so CMA explores a small coefficient vector z and
  # the dense weights are reconstructed through a fixed random projection --
  # standard random-subspace black-box optimization.  z=0 reproduces the
  # zero-init (single-read-equivalent) baseline exactly.
  qrecon = None
  if qrefine_subspace_dim > 0 and "qrefine" in base_rule:
    qw = base_rule["qrefine"]["w"]
    in_dim, out_dim = int(qw.shape[0]), int(qw.shape[1])
    prng = np.random.default_rng(seed + 9182)
    P = prng.normal(0.0, 1.0, size=(in_dim * out_dim, qrefine_subspace_dim)).astype(np.float32)
    P /= np.sqrt(qrefine_subspace_dim)
    P = jnp.array(P)
    init_heads["qrefine_z"] = jnp.zeros((qrefine_subspace_dim,), dtype=jnp.float32)

    def qrecon(z, c):
      w = jnp.reshape(c["P"] @ z, (in_dim, out_dim))
      return {"w": w, "b": jnp.zeros((out_dim,), dtype=jnp.float32)}
  # Optional random-subspace search over the CORE rule substrate.  The
  # bootstrap trains the substrate for statistic exposure, not regret — the
  # oracle-gap evidence says end-to-end fitness shaping of the bulk weights is
  # the largest unexplored direction.  Same random-subspace trick as qrefine:
  # z=0 reproduces the bootstrap substrate exactly; perturbations are scaled
  # per-leaf by the leaf's init std so exploration is scale-calibrated.
  core_recon = None
  if core_subspace_dim > 0:
    managed = set(HEAD_KEYS) | {"pi_in_scale", "key_in_scale", "qrefine"}
    core_keys = [k for k in base_rule if k not in managed and not str(k).startswith("_")]
    if core_keys_subset is not None:
      core_keys = [k for k in core_keys if k in set(core_keys_subset)]
    core_dict = {k: base_rule[k] for k in core_keys}
    core_flat0, core_unflat = ravel_pytree(core_dict)
    ncore = int(core_flat0.size)
    prngc = np.random.default_rng(seed + 4217)
    Pc = prngc.normal(0.0, 1.0, size=(ncore, core_subspace_dim)).astype(np.float32)
    Pc /= np.sqrt(core_subspace_dim)
    # per-leaf scaling: rows belonging to each leaf scaled by that leaf's std
    ofs = 0
    for leaf in jax.tree.leaves(core_dict):
      n = int(np.prod(leaf.shape))
      lstd = float(np.std(np.array(leaf))) + 1e-8
      Pc[ofs:ofs + n] *= (core_scale * lstd)
      ofs += n
    assert ofs == ncore, (ofs, ncore)
    Pc = jnp.array(Pc)
    core_flat0j = jnp.array(core_flat0, dtype=jnp.float32)
    init_heads["core_z"] = jnp.zeros((core_subspace_dim,), dtype=jnp.float32)

    def core_recon(z, c):
      return core_unflat(c["core0"] + c["Pc"] @ z)
  flat0, unflat = ravel_pytree(init_heads)
  D = int(flat0.size)
  # Program-side head vector: superset layout; act_idx maps the D trainables in.
  sup_heads = ({k: base_rule[k] for k in HEAD_KEYS if k in base_rule} | init_heads) if exact_engine else init_heads
  sup0, sup_unflat = ravel_pytree(sup_heads)
  sup_pos = sup_unflat(jnp.arange(sup0.size, dtype=jnp.float32))
  act_idx = np.asarray(ravel_pytree({k: sup_pos[k] for k in init_heads})[0]).astype(np.int64)
  sup0 = np.asarray(sup0, dtype=np.float32)

  def head_in(v):
    # (..., D) float64 CMA vector(s) -> (..., Dsup) float32 program input.
    v32 = np.asarray(v, dtype=np.float32)
    out = np.broadcast_to(sup0, v32.shape[:-1] + sup0.shape).copy()
    out[..., act_idx] = v32
    return jnp.asarray(out)

  # Run-specific values the programs read: jit arguments with exact_engine,
  # closed-over compile-time constants otherwise (see _program).
  _static = (bool, int, float, str, type(None))
  base_static = {k: v for k, v in base_rule.items() if isinstance(v, _static)}
  consts = {"rule": {k: v for k, v in base_rule.items() if not isinstance(v, _static)},
            "rm": rule_impl.initial_memory(12, B, **memconfig)}
  if qrecon is not None:
    consts["P"] = P
  if core_recon is not None:
    consts["Pc"] = Pc; consts["core0"] = core_flat0j

  def expand_pi_scale(g):
    return jnp.concatenate([jnp.full((n,), g[i], dtype=jnp.float32) for i, n in enumerate(pi_scale_pieces)])

  def with_head(v, c):
    # v: program-side (superset) head vector; c: consts pytree.
    hd = sup_unflat(jnp.asarray(v, dtype=jnp.float32))
    pg = hd.pop("pi_scale_group"); kg = hd.pop("key_scale_group")
    extra = {}
    if qrecon is not None:
      extra["qrefine"] = qrecon(hd.pop("qrefine_z"), c)
    if core_recon is not None:
      extra = extra | core_recon(hd.pop("core_z"), c)
    return c["rule"] | base_static | hd | extra | {
      "pi_in_scale": expand_pi_scale(pg),
      "key_in_scale": jnp.concatenate([jnp.full((key_scale_width,), kg[i], dtype=jnp.float32) for i in range(key_scale_groups)])}

  agents = {g["name"]: init_agent_for_group(g, seed=100 + seed, hidden=hidden, obs_dim=obs_dim + 1)
            for g in groups}

  def _program(f, agent):
    # f(headv, c, agent, *data).  exact_engine: consts and agent are jit
    # arguments (persistent-cache-stable programs).  Legacy: they are closed
    # over, i.e. compile-time constants exactly as in the pre-engine code; the
    # returned callable keeps the same signature and ignores the passed c/agent.
    if exact_engine:
      return jax.jit(f)
    jf = jax.jit(lambda h, *data: f(h, consts, agent, *data))
    return lambda h, c, a, *data: jf(h, *data)

  def make_group_fitness(gcfg):
    S, A, H = gcfg["num_states"], gcfg["num_actions"], gcfg["horizon"]
    T = H

    def one_fitness(headv, c, ap, arrays, qtab, vtab, init_obs, rngs):
      rp = with_head(headv, c)
      rm = c["rm"]
      es, obs = init_obs
      h0 = compact_agent.initial_state(B, HID)
      os0 = Adam.init(ap)
      env = dict(arrays)
      env.update({"batch_size": B, "num_states": S, "num_actions": A, "horizon": H,
                  "obs_dim": arrays["embed"].shape[-1] + 1, "transition": None})

      env_step = mdps.Stepper(env)  # also exposes noise/given_noise: rollout RNG hoisted out of the scan

      _soft_hard = make_zero_hidden_regret_soft_hard(env, qtab, vtab, A, HID, stride=4)
      _modal_returns = make_modal_returns(env, A, HID)

      def validation_fn(p):
        soft, hard = _soft_hard(p)
        mr = _modal_returns(p)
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

    def fitness(headv, c, ap, env, qtab, vtab, init_obs, rngs):
      return jnp.mean(jax.vmap(lambda e, q, v, x, r: one_fitness(headv, c, ap, e, q, v, x, r))(env, qtab, vtab, init_obs, rngs))

    def popfitness(headvs, c, ap, env, qtab, vtab, init_obs, rngs):
      return jax.vmap(lambda hh: fitness(hh, c, ap, env, qtab, vtab, init_obs, rngs))(headvs)
    ap = agents[gcfg["name"]]
    return _program(popfitness, ap), _program(fitness, ap), T

  group_fns = {g["name"]: make_group_fitness(g) for g in groups}

  catch_fns = None
  catch_agent = None
  if include_catch:
    from nanodisco import catch as catch_mod
    CA = 3
    CATCH_K = 80
    cap = compact_agent.init_params(jax.random.PRNGKey(300 + seed), 64, CA, hidden=64,
                                    latent=8, rank=8, torso=(64,), key_dim=32, key_mode=3)
    catch_agent = cap

    def catch_one(headv, c, cap, init_esobs, rngs):
      rp = with_head(headv, c)
      crm = c["rm"]
      env = catch_mod.init(batch, 8, 8)
      es, obs = init_esobs
      h0 = compact_agent.initial_state(batch, 64)
      os0 = Adam.init(cap)

      def env_step(rng, state, action):
        return catch_mod.step(rng, state, action, env)

      def validation_fn(p):
        keys = jax.random.split(jax.random.PRNGKey(999), 32)

        def one(k):
          es1, obs1, _, _ = catch_mod.reset(jax.random.split(k)[0],
                                            {"batch_size": 1, "rows": 8, "cols": 8, "num_actions": CA})
          h1 = compact_agent.initial_state(1, 64)

          def step(carry, _):
            es_c, obs_c, h_c = carry
            out, nh = compact_agent.forward(p, h_c, obs_c, CA)
            act = jnp.argmax(out["logits"], axis=-1).astype(jnp.int32)
            es2, obs2, r, term = catch_mod.step(None, es_c, act,
                                                {"batch_size": 1, "rows": 8, "cols": 8, "num_actions": CA})
            nh = jnp.where(term[:, None], jnp.zeros_like(nh), nh)
            return (es2, obs2, nh), r
          (_, _, _), rr = jax.lax.scan(step, (es1, obs1, h1), jnp.arange(8))
          return jnp.sum(rr)
        return jnp.mean(jax.vmap(one)(keys)) - 1.0
      finals, vals = meta_train.scan_online_inner_updates_adam_curve(
          cap, os0, rp, crm, env_step, es, obs, h0, rngs, CA, 64, 1e-2,
          validation_fn, y_cost=y_cost, z_cost=z_cost, inner_backprop=False,
          rule_impl=rule_impl, validation_stride=5)
      late = vals[-8:]
      finite = jnp.isfinite(late)
      latemin = jnp.min(jnp.where(finite, late, -1.0))
      return 0.25 * jnp.nanmean(vals) + 0.35 * jnp.nanmean(vals[-25:]) + 0.40 * latemin

    def catch_popfitness(headvs, c, cap, init_esobs, rngs):
      return jax.vmap(lambda hh: catch_one(hh, c, cap, init_esobs, rngs))(headvs)

    def catch_fitness(headv, c, cap, init_esobs, rngs):
      return catch_one(headv, c, cap, init_esobs, rngs)

    catch_fns = (_program(catch_popfitness, cap), _program(catch_fitness, cap))

    def make_catch_inputs(sd):
      env1 = {"batch_size": batch, "rows": 8, "cols": 8, "num_actions": CA}
      keys = jax.random.split(jax.random.PRNGKey(sd), batch)
      es, obs, _, _ = catch_mod.reset(jax.random.PRNGKey(sd + 1), catch_mod.init(batch, 8, 8))
      return (es, obs), jax.random.split(jax.random.PRNGKey(sd + 2), (CATCH_K, 8))

    catch_val_inputs = make_catch_inputs(7777)


  pixel_fns = {}
  pixel_agents = {}
  pixel_inputs_fn = {}
  if pixel_envs:
    from nanodisco import pixelenvs
    # Per-env reference constants: random-policy and stretch-target reward rates,
    # used only to put pixel fitness on a regret-comparable scale so adversarial
    # weighting treats these terms fairly.  Ranking within a generation is
    # scale-invariant; the constants only affect cross-term weighting.
    PIXREF = {"Freeway-MinAtar": (0.0001, 0.02), "Breakout-MinAtar": (0.040, 0.10),
              "Asterix-MinAtar": (0.010, 0.02), "SpaceInvaders-MinAtar": (0.073, 0.20),
              "MemoryChain-bsuite": (0.0, 0.16), "Catch-bsuite": (0.0, 0.11),
              "Seaquest-MinAtar": (0.004, 0.02), "UmbrellaChain-bsuite": (0.0, 0.05),
              "MountainCar-v0": (-1000.0, -100.0), "Acrobot-v1": (-500.0, -80.0),
              "DeepSea-bsuite": (-0.2, 0.5)}
    for pname in pixel_envs:
      penv = pixelenvs.make_env(pname.split("#")[0], batch, 20)
      PA = penv["num_actions"]
      podim = penv["obs_dim"]
      pap = compact_agent.init_params(jax.random.PRNGKey(400 + seed + len(pname)), podim, PA,
                                      hidden=64, latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)
      peval_env = pixelenvs.make_env(pname.split("#")[0], batch, 20)
      r0, rt = PIXREF.get(pname.split("#")[0], (0.0, 0.05))

      def make_pixel_one(penv=penv, PA=PA, peval_env=peval_env, r0=r0, rt=rt):
        def pixel_one(headv, c, pap, init_carryobs, rngs):
          rp = with_head(headv, c)
          prm = c["rm"]
          carry, obs = init_carryobs
          h0 = compact_agent.initial_state(batch, 64)
          os0 = Adam.init(pap)

          def env_step(rng, state, action):
            return penv["step"](rng, state, action)

          probe = pixelenvs.make_probe_eval(peval_env, 64, PA, chunk_steps=200, greedy=True)

          def validation_fn(p):
            return probe(p)
          finals, vals = meta_train.scan_online_inner_updates_adam_curve(
              pap, os0, rp, prm, env_step, carry, obs, h0, rngs, PA, 64, 1e-2,
              validation_fn, y_cost=y_cost, z_cost=z_cost, inner_backprop=False,
              rule_impl=rule_impl, validation_stride=10)
          late = vals[-6:]
          finite = jnp.isfinite(late)
          latemin = jnp.min(jnp.where(finite, late, 0.0))
          rawrate = 0.25 * jnp.nanmean(vals) + 0.35 * jnp.nanmean(vals[-15:]) + 0.40 * latemin
          return (rawrate - r0) / (rt - r0) - 1.0
        return pixel_one
      one = make_pixel_one()

      def pixel_popfitness(headvs, c, pap, init_carryobs, rngs, one=one):
        return jax.vmap(lambda hh: one(hh, c, pap, init_carryobs, rngs))(headvs)
      pixel_fns[pname] = (_program(pixel_popfitness, pap), _program(one, pap))
      pixel_agents[pname] = pap

      def make_pin(sd, penv=penv, psteps=int(pixel_inner_steps.get(pname.split("#")[0], 120)) if isinstance(pixel_inner_steps, dict) else int(pixel_inner_steps)):
        keys = jax.random.split(jax.random.PRNGKey(sd), 1)[0]
        carry, obs = penv["reset"](jax.random.PRNGKey(sd + 1))
        return (carry, obs), jax.random.split(jax.random.PRNGKey(sd + 2), (psteps, 20))
      pixel_inputs_fn[pname] = make_pin

  group_fns = dict(group_fns)

  def make_rngs(sd, T):
    return jax.random.split(jax.random.PRNGKey(sd), (scen_per_group, K, T))

  _gen_env_cache = {}

  def build_gen_envs(gen):
    # Env batches are a pure function of rotate = gen // rotate_every: build them
    # once per rotation instead of every generation (host numpy loops, q_tables,
    # H2D copies).  Identical arrays; callers only read them.
    rotate = gen // rotate_every
    if rotate in _gen_env_cache:
      return _gen_env_cache[rotate]
    _gen_env_cache.clear()
    out = {}
    for gi, g in enumerate(groups):
      arrays, qtab, vtab, init_obs = make_group_batch(
          200000 + 917 * rotate + 13 * gi + seed * 7919, g, scen_per_group, batch, families=families, chain_boost=min(rotate, 4))
      T = g["horizon"]
      rngs = jax.random.split(jax.random.PRNGKey(100000 + rotate * 31 + gi), (scen_per_group, K, T))
      out[g["name"]] = (arrays, qtab, vtab, init_obs, rngs)
    _gen_env_cache[rotate] = out
    return out

  def gen_catch_inputs(gen):
    rotate = gen // rotate_every
    return make_catch_inputs(5000 + rotate * 13)

  # Fixed validation batches (heldout-ish within-run comparison) for center/elite tracking.
  val_envs = {}
  for gi, g in enumerate(groups):
    arrays, qtab, vtab, init_obs = make_group_batch(1000 + 13 * gi, g, scen_per_group, batch, families=families)
    T = g["horizon"]
    rngs = jax.random.split(jax.random.PRNGKey(888 + gi), (scen_per_group, K, T))
    val_envs[g["name"]] = (arrays, qtab, vtab, init_obs, rngs)

  pixel_val_inputs = {pn: pixel_inputs_fn[pn](7777 + 31 * i) for i, pn in enumerate(pixel_envs)} if pixel_envs else None

  def gen_pixel_inputs(gen):
    rotate = gen // rotate_every
    return {pn: pixel_inputs_fn[pn](6000 + rotate * 17 + 31 * i) for i, pn in enumerate(pixel_envs)} if pixel_envs else None

  nterms = len(groups) + (1 if include_catch else 0) + len(pixel_envs)

  group_names = [g["name"] for g in groups]

  def _eval_terms(which, headv, envs, catch_inputs, pixel_inputs):
    # which: 0 = population program, 1 = single-member program.  With
    # exact_engine all terms are dispatched before the single host fetch.
    sync = (lambda a: a) if exact_engine else jax.device_get
    out = []
    for g in groups:
      out.append(sync(group_fns[g["name"]][which](headv, consts, agents[g["name"]], *envs[g["name"]])))
    if include_catch and catch_inputs is not None:
      out.append(sync(catch_fns[which](headv, consts, catch_agent, *catch_inputs)))
    if pixel_envs and pixel_inputs is not None:
      for pname in pixel_envs:
        out.append(sync(pixel_fns[pname][which](headv, consts, pixel_agents[pname], *pixel_inputs[pname])))
    return jax.device_get(out)

  def popfitness_by_group(headvs, envs, catch_inputs=None, pixel_inputs=None):
    return np.stack([np.array(o) for o in _eval_terms(0, headvs, envs, catch_inputs, pixel_inputs)], axis=0)  # (nterms, pop)

  def fitness_by_group(headv, envs, catch_inputs=None, pixel_inputs=None):
    return np.array([float(o) for o in _eval_terms(1, headv, envs, catch_inputs, pixel_inputs)])

  adv_ema = np.zeros(nterms)  # EMA of per-group validation fitness of the mean
  adv_initialized = False

  def adv_weights(valfits, update_ema=True):
    nonlocal adv_ema, adv_initialized
    if not adversarial:
      return np.full(nterms, 1.0 / nterms)
    if not adv_initialized:
      ema = valfits.copy()
      if update_ema:
        adv_ema = ema; adv_initialized = True
    else:
      ema = 0.7 * adv_ema + 0.3 * valfits
      if update_ema:
        adv_ema = ema
    # weak groups (low fitness -> more negative) get weight, but tempered:
    # the failure mode of pure adversarial weighting is collapse onto a single
    # weakest group, which destroys breadth pressure everywhere else.  Floor at
    # a fraction of uniform so every group keeps meaningful selection weight.
    z = ema - np.mean(ema)
    w = np.exp(-adv_eta * z / (np.std(ema) + 1e-6))
    w = w / np.sum(w)
    floor = 0.5 / nterms
    w = floor + (1.0 - floor * nterms) * w
    # cap: no single term may dominate selection pressure.  Round-4 evidence:
    # catch absorbed 43% of weight and substrate drift destroyed breadth.
    cap = 2.0 / nterms
    for _ in range(8):
      over = w > cap
      if not over.any():
        break
      excess = np.sum(w[over] - cap)
      w[over] = cap
      under = ~over
      if under.any():
        w[under] += excess * w[under] / np.sum(w[under])
    return w / np.sum(w)

  def combine(per_group, w):
    # per_group: (nterms, pop) or (nterms,)
    return np.sum(per_group * w.reshape((-1,) + (1,) * (per_group.ndim - 1)), axis=0)

  def full_popfitness(headvs, envs, catch_inputs=None, w=None, pixel_inputs=None):
    pg = popfitness_by_group(headvs, envs, catch_inputs, pixel_inputs)
    if w is None:
      w = np.full(nterms, 1.0 / nterms)
    return jnp.array(combine(pg, w), dtype=jnp.float32)

  def val_pair_by_group(a, b):
    # center/elite validation evals as one 2-member population call per term.
    pg = popfitness_by_group(head_in(np.stack([a, b])), val_envs,
                             catch_val_inputs if include_catch else None, pixel_val_inputs)
    return np.array([float(v) for v in pg[:, 0]]), np.array([float(v) for v in pg[:, 1]])

  def full_fitness(headv, envs, catch_inputs=None, w=None, pixel_inputs=None):
    fg = fitness_by_group(headv, envs, catch_inputs, pixel_inputs)
    if w is None:
      w = np.full(nterms, 1.0 / nterms)
    return float(combine(fg, w)), fg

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
  center_fg = None
  if log or adversarial:
    if log:
      print("compile groups cma dim", D, "pop", pop, "groups", len(groups),
            "scen/group", scen_per_group, flush=True)
    if batch_val_evals:
      init_fg = val_pair_by_group(mean, mean)[0]
      initv = float(combine(init_fg, np.full(nterms, 1.0 / nterms)))
    else:
      initv, init_fg = full_fitness(head_in(mean), val_envs, catch_val_inputs if include_catch else None, pixel_inputs=pixel_val_inputs)
    center_fg = init_fg  # per-term val fitness of the current mean (E1 reuse)
    if log:
      print("initial", initv, flush=True)
    if adversarial:
      adv_ema = init_fg.copy(); adv_initialized = True

  def snapshot(final=False):
    snap = {"rule": jax.device_get(with_head(head_in(mean), consts)), "best_rule": jax.device_get(with_head(head_in(bestmean), consts)),
            "initial_rule": jax.device_get(base_rule), "agents": jax.device_get(agents),
            "config": dict(B=B, K=K, HID=HID, groups=[g["name"] for g in groups]),
            "memconfig": dict(memconfig)}
    if _meta0 is not None:
      snap["meta"] = lineage.snapshot_meta(_meta0, len(hist), hist, best, snap["rule"], time.time() - t0, final)
    return snap

  for gen in range(iters):
    C = (C + C.T) / 2.0
    eigval, eigvecs = np.linalg.eigh(C); eigval = np.maximum(eigval, 1e-12)
    Dhalf = np.sqrt(eigval)
    z = rng.standard_normal((pop, D)); y = z @ (eigvecs * Dhalf).T
    x = mean + sigma * y
    gen_envs = build_gen_envs(gen)
    if adversarial:
      # center_fg is the val eval of exactly this mean (initial or previous center)
      if not (exact_engine and center_fg is not None):
        center_fg = fitness_by_group(head_in(mean), val_envs, catch_val_inputs if include_catch else None, pixel_inputs=pixel_val_inputs)
      w = adv_weights(center_fg)
    else:
      w = None
    fits = np.array(full_popfitness(head_in(x), gen_envs, gen_catch_inputs(gen) if include_catch else None, w=w, pixel_inputs=gen_pixel_inputs(gen)))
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
    if batch_val_evals:
      center_fg, elite_fg = val_pair_by_group(mean, x[order[0]])
      wu = np.full(nterms, 1.0 / nterms)
      center, elite = float(combine(center_fg, wu)), float(combine(elite_fg, wu))
    else:
      center, center_fg = full_fitness(head_in(mean), val_envs, catch_val_inputs if include_catch else None, pixel_inputs=pixel_val_inputs)
      elite, _ = full_fitness(head_in(x[order[0]]), val_envs, catch_val_inputs if include_catch else None, pixel_inputs=pixel_val_inputs)
    hist.append(center)
    if elite > best:
      best = elite; bestmean = x[order[0]].copy()
    if center > best:
      best = center; bestmean = mean.copy()
    if trace is not None:
      trace.append({"mean": mean.copy(), "sigma": sigma, "fits": np.array(fits), "w": None if w is None else np.array(w),
                    "center": center, "center_fg": np.array(center_fg), "elite": elite, "t": time.time() - t0})
    if log and gen in (0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200):
      print(gen, "center", round(center, 4), "eliteval", round(elite, 4),
            "trainmax", round(float(fits[order[0]]), 4),
            "meanfit", round(float(np.mean(fits)), 4), "sigma", round(sigma, 4),
            "best", round(best, 4), "elapsed", round(time.time() - t0, 1), flush=True)
      if adversarial:
        print("   advw", np.round(adv_weights(center_fg, update_ema=False), 3), flush=True)
    if (gen + 1) % 20 == 0 and out_path:
      pickle.dump(snapshot(), open(out_path, "wb"))
    if time_limit and time.time() - t0 > time_limit:
      break
  if out_path:
    pickle.dump(snapshot(final=True), open(out_path, "wb"))
  return snapshot(final=True), {"hist": hist, "best": best, "seconds": time.time() - t0}
