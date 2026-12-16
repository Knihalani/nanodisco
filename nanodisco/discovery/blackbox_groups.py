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
import functools
import numpy as np
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from nanodisco import mdps, agent as compact_agent, meta_train
from nanodisco.core import Adam
from nanodisco.mdp_validate import zero_hidden_regret_soft_hard, modal_returns, make_zero_hidden_regret_soft_hard, make_modal_returns
from nanodisco.envgroups import GROUP_CONFIGS, make_group_batch, init_agent_for_group, init_agents_for_group
from nanodisco.discovery.blackbox_cma import HEAD_KEYS
from nanodisco.discovery import lineage
from nanodisco.discovery import objective


# JAX config context managers (jax.default_matmul_precision(...), default_device, ...)
# are thread-local: pool threads would trace under the global values.  The caller's
# effective values are re-entered in the worker, but only where they differ, so the
# normal case touches nothing (same trace contexts, same executables).
_TL_STATES = ("default_matmul_precision", "default_device", "numpy_rank_promotion",
              "numpy_dtype_promotion", "debug_nans", "debug_infs")


def _thread_ctx():
  from jax._src import config as jcfg
  return [(getattr(jcfg, n), getattr(jcfg, n).value) for n in _TL_STATES if hasattr(jcfg, n)]


def _in_ctx(ctx, fn):
  import contextlib
  with contextlib.ExitStack() as es:
    for st, v in ctx:
      if st.value != v:
        es.enter_context(st(v))
    return fn()


_TERM_POOL = []


def _term_pool():
  """Shared thread pool for concurrent fitness-term dispatch, or None when disabled."""
  import os
  tt = os.environ.get("ND_TERM_THREADS", "auto")
  if not (tt == "1" or (tt == "auto" and jax.default_backend() == "cpu")):
    return None
  if not _TERM_POOL:
    from concurrent.futures import ThreadPoolExecutor
    _TERM_POOL.append(ThreadPoolExecutor(max_workers=8, thread_name_prefix="nd_term"))
  return _TERM_POOL[0]


def cma_refine_groups(rule_impl, base_rule, memconfig,
                      batch=24, scen_per_group=6, pop=24, iters=80,
                      groups=GROUP_CONFIGS, inner_steps=50, hidden=64, obs_dim=16,
                      rotate_every=3, y_cost=0.0, z_cost=0.0, include_catch=False,
                      pi_scale_pieces=None, key_scale_groups=4, key_scale_width=16,
                      time_limit=None, out_path=None, log=True, seed=0,
                      adversarial=False, adv_eta=1.0, qrefine_subspace_dim=0,
                      core_subspace_dim=0, core_scale=0.3, pixel_envs=(), pixel_inner_steps=60,
                      families=None, train_keys=None, core_keys_subset=None, trace=None,
                      exact_engine=True, batch_val_evals=False, snapshot_meta=None, parent_info=None,
                      resume_state=None, save_cma_state=False, diag=False,
                      late_mode="legacy", late_points=6, late_temp=0.25,
                      family_rotation=False, agent_init="fixed",
                      term_norm=None, term_reliability=False, reliability_default=0.5,
                      adv_scale_invariant=False,
                      train_scen_per_group=None, train_inner_steps=None,
                      sh_schedule=None, sh_chunk=None, guard_every=1, eval_hook=None,
                      group_agg=None, group_agg_temp=1.0, sigma0=0.08, best_floor=None):
  # Objective-correctness flags (defaults reproduce the legacy objective bitwise):
  #   best_floor: None (legacy) or a float f >= 0.  A center/elite candidate may become the
  #     wave's best only if no term's validation fitness falls more than f frozen val scales
  #     (val_scale; term_spread / 1 without term_norm) below the start rule's.  Round 12: a
  #     uniform z-mean let five improving groups outvote collapsing hidim/hidimlong in the
  #     best-rule choice (held-out -14/-23% auc); this makes that choice non-compensatory.
  #     If no candidate qualifies the wave returns its start rule.
  #   sigma0: initial CMA step size (0.08 = legacy; R29 recommends 0.15 together
  #     with a hidim-protecting group_agg / gate).
  #   group_agg: None (weighted mean of the standardized terms) | "softmin" |
  #     "min" -- non-compensatory per-candidate aggregation of the term_norm
  #     scores in the population fitness (R29: under a uniform z-mean, four
  #     improving groups outvote a degrading hidim).  softmin =
  #     -T*log(sum_g w_g exp(-z_g/T)), T = group_agg_temp (T->inf: weighted
  #     mean; T->0: min over groups with w_g > 0).  Requires term_norm.  The
  #     single-candidate center/elite val_combine stays the weighted mean.
  #   late_mode: "legacy" keeps the strict late-min term, which is the NaN fill
  #     constant whenever validation_stride > 1 (see objective.curve_fitness);
  #     "min" / "softmin" / "drawdown" compute it over validated points only.
  #   family_rotation: offset the family cycle by (rotation + group) * n_train_scen
  #     so every family is sampled when scen < len(families); val_envs offset
  #     by group * scen_per_group so the fixed validation set covers all families.
  #   agent_init: "fixed" = one frozen init per group for the whole wave;
  #     "per_scenario" = a fresh init per scenario per rotation (catch: per
  #     rotation), passed as a vmapped argument; shared by all members (CRN).
  #   term_norm: None | "rank" | "z" -- standardize each term across the
  #     population before weighting so the noisiest raw scale cannot dominate.
  #   term_reliability: further scale term weights by signal/(signal+noise)
  #     estimated from member x scenario replicates (terms without scenario
  #     replicates use reliability_default).
  #   adv_scale_invariant: adversarial weights from per-term progress in units
  #     of that term's population spread instead of raw cross-term levels.
  # Fidelity-allocation options (all default to the original behaviour):
  #  train_scen_per_group: instances per group per generation used for RANKING
  #    (validation/guard batches keep scen_per_group).  Decouples pop from the
  #    instance budget.
  #  (family_rotation: see above; with few instances it also matters here,
  #    otherwise 1 scenario/group would only ever see families[0].)
  #  train_inner_steps: inner steps K for ranking; the center/elite guard keeps
  #    inner_steps.
  #  sh_schedule: successive halving over K, a sequence of (K_r, frac_r) with
  #    increasing K_r and frac_0 == 1: rung r runs the top frac_r of members to
  #    K_r by exact continuation of the saved inner carry (no K-prefix
  #    recompute).  Members are ranked lexicographically by (highest rung
  #    reached, fitness there); with the last frac >= mu/pop, CMA's truncation
  #    selection (mu = pop//4) only ever sees top-rung fitnesses.  Catch/pixel
  #    terms (if enabled) are evaluated once per member at their usual fidelity
  #    and added at every rung.  Experimental: not a recommended setting (no
  #    measured gain over a single rung; high host RAM for the saved carries).
  #  sh_chunk: run every inner-loop call (all rungs) at a fixed member width W
  #    (last chunk padded).  XLA codegen depends on the vmap width, so without
  #    this a member's curve differs from the straight run at ~1 ulp level;
  #    with it the promoted members' K_c curves/carries are bitwise those of a
  #    straight K_c run at width W.  None = one call per rung (fewer launches).
  #  guard_every: evaluate center/elite on the K=inner_steps val batch only
  #    every N generations (and on the last); best tracking happens then.
  #    S4-0 exact resume with guard_every > 1 needs each segment's last gen
  #    to be a scheduled guard ((iters-1) % guard_every == 0): the forced
  #    last-gen guard otherwise adds a guard the straight run does not have.
  #    diag is not trajectory-neutral under term_reliability (its group rows
  #    and reliabilities come from the rep program: ~1-ulp drift).
  #  eval_hook: bench affordance -- if given, return eval_hook(api) right after
  #    setup instead of running CMA (api exposes the per-generation evaluator;
  #    its callables take D-dim CMA vectors, see the eval_hook block below).
  #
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
  #
  # Exact checkpoint/resume (S4-0; all defaults reproduce the legacy run):
  #  - save_cma_state: snapshot() additionally carries "cma_state", the full
  #    optimizer state after the last completed generation (mean, C, sigma, ps,
  #    pc, numpy rng bit-generator state, next gen index, adv_ema,
  #    adv_initialized, best, bestmean, hist, center_fg, elapsed seconds).
  #  - resume_state: a snapshot dict (or its "cma_state") from a run with the
  #    same rule/config/seed.  All CMA state is restored, the initial
  #    validation eval is skipped (center_fg/adv_ema are restored instead) and
  #    the loop continues at range(gen0, iters): run(a) -> resume -> run(b)
  #    is bitwise identical to run(a+b).  t0 is shifted by the stored elapsed
  #    seconds (trace "t" and info["seconds"] are cumulative); time_limit is a
  #    per-invocation budget, so a time-limited wave can be continued with the
  #    same script.
  # diag (host-only instruments, trajectory unchanged): per generation, log
  # per-term per-replicate fitness, split-half / ANOVA reliability (r2_t,
  # rho_t, combined rho, lambda*rho/D), ||C-I||_F, sigma vs the null-CSA
  # prediction, and a ridge gradient over the last 3 generations with its
  # split-half cosine.  Rows also form the evaluation database (x as fed to
  # the programs, per-term/per-replicate fits, gen, env seeds).  Written to
  # out_path + ".diag.npz" (".diag.gNNNN.npz" for a resumed segment starting
  # at gen NNNN) and returned in info["diag"].  The group population program
  # additionally returns its raw validation curves (see popfitness_rep); the
  # fits it returns stay bitwise identical.  Catch/pixel terms have no
  # replicate axis (their reliability entries are not computed).
  _call_args = dict(locals())  # before any local binding: call arguments only
  assert late_mode in objective.LATE_MODES, late_mode
  assert agent_init in ("fixed", "per_scenario"), agent_init
  assert group_agg in objective.GROUP_AGGS, group_agg
  if term_norm == "none":
    term_norm = None
  assert term_norm in (None, "rank", "z"), term_norm
  if guard_every > 1 and save_cma_state and (iters - 1) % guard_every != 0:
    print(f"WARNING: guard_every={guard_every} with iters={iters}: the forced last-gen guard is not on the "
          "guard schedule, so resuming from this checkpoint is not bitwise a straight run", flush=True)
  assert group_agg is None or term_norm, "group_agg needs term_norm (aggregates standardized terms)"
  per_scen_init = agent_init == "per_scenario"
  _flag_defaults = dict(late_mode="legacy", family_rotation=False, agent_init="fixed", term_norm=None,
                        term_reliability=False, adv_scale_invariant=False, group_agg=None)
  _flag_values = dict(late_mode=late_mode, family_rotation=family_rotation, agent_init=agent_init,
                      term_norm=term_norm, term_reliability=term_reliability, adv_scale_invariant=adv_scale_invariant,
                      group_agg=group_agg)
  objective_flags = ({k: v for k, v in _flag_values.items()} | dict(late_points=late_points, late_temp=late_temp)
                     | (dict(group_agg_temp=group_agg_temp) if group_agg is not None else {})
                     if _flag_values != _flag_defaults else None)
  from nanodisco import compilecache as _cc
  _cc.enable_if_unset()  # waves recompile ~16 large programs per phase/restart
  B = batch
  HID = hidden
  K = inner_steps
  # train_scen_per_group: an int, or a dict {group_name: n, "default": n} for per-group ranking
  # instances (R32: hidim's per-term signal is the weakest of any group, so it needs more
  # replicates per generation).  Validation/guard batches keep scen_per_group.
  _tsp, group_train_scen = train_scen_per_group, {}
  if isinstance(_tsp, dict):
    group_train_scen = {str(k): int(v) for k, v in _tsp.items() if k != "default"}
    _tsp = _tsp.get("default")
  n_train_scen = int(_tsp) if _tsp is not None else scen_per_group
  if sh_schedule is not None:
    sh_schedule = tuple((int(k), float(f)) for k, f in sh_schedule)
    assert all(sh_schedule[i][0] < sh_schedule[i + 1][0] for i in range(len(sh_schedule) - 1))
    assert sh_schedule[0][1] == 1.0
    K_gen = sh_schedule[-1][0]
  else:
    K_gen = int(train_inner_steps) if train_inner_steps is not None else K
  # family_rotation is handled by build_gen_envs on both paths, so it alone
  # does not route ranking through the segment evaluator.
  fidelity_opts = (n_train_scen != scen_per_group or K_gen != K
                   or any(v != scen_per_group for v in group_train_scen.values())
                   or sh_schedule is not None)

  keys_to_train = set(train_keys) if train_keys is not None else set(HEAD_KEYS)
  _meta0 = None
  if lineage.snapshot_meta_enabled(snapshot_meta):
    _meta0 = lineage.start_meta("blackbox_groups.cma_refine_groups", _call_args, rule_impl=rule_impl,
                                head_keys=HEAD_KEYS, parent_info=parent_info, base_rule=base_rule)
    _meta0["keys_to_train"] = sorted(keys_to_train)
  # scalar trainables that may be absent from the base artifact: zero-init means
  # z=0 reproduces the base rule exactly, so adding them to a phase is risk-free.
  def _with_ce(rm, nb, agent_p, n_act):
    # R30 CE planner leaves (per group: action count differs); identity when ND_CE_PLAN is off.
    ext = getattr(rule_impl, "ce_extend_memory", None)
    return rm if ext is None else ext(rm, nb, agent_p, n_act)
  SCALAR_DEFAULTS = {"nov_gain": 0.0, "ce_alpha": float(getattr(rule_impl, "CE_ALPHA", 1.0)),  # ce_alpha: train_keys opt-in (ND_CE_PLAN)
                     # learned CE trust gate (train_keys opt-in); zeros = the ungated planner exactly
                     "ce_gate": np.zeros((int(getattr(rule_impl, "CE_GATE_DIM", 5)),), np.float32)}
  init_heads = {k: base_rule[k] for k in HEAD_KEYS if k in base_rule and k in keys_to_train}
  for k in keys_to_train:
    if k not in init_heads and k in base_rule:
      init_heads[k] = base_rule[k]
    elif k not in init_heads and k in SCALAR_DEFAULTS:
      init_heads[k] = jnp.asarray(SCALAR_DEFAULTS[k], dtype=jnp.float32)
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
  if hasattr(rule_impl, "ce_rule_static"):
    # record whether this run's candidates were evaluated with the CE planner (memory
    # built through _with_ce), so deployment can switch it on (apply_artifact_arch).
    # Identity on the default CE-free path.
    base_static = rule_impl.ce_rule_static(base_static, base_rule, bool(getattr(rule_impl, "CE_PLAN", False)))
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

    def one_fitness(headv, c, ap, arrays, qtab, vtab, init_obs, rngs, return_vals=False):
      rp = with_head(headv, c)
      rm = _with_ce(c["rm"], B, ap, A)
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
      fit = objective.curve_fitness(vals, late_mode, stride=5, late_points=late_points,
                                    fill=-1.0, legacy_late=8, tail=25, temp=late_temp)
      return (fit, vals) if return_vals else fit

    if not per_scen_init:
      def scen_fitness(headv, c, ap, env, qtab, vtab, init_obs, rngs):
        return jax.vmap(lambda e, q, v, x, r: one_fitness(headv, c, ap, e, q, v, x, r))(env, qtab, vtab, init_obs, rngs)

      def fitness(headv, c, ap, env, qtab, vtab, init_obs, rngs):
        return jnp.mean(jax.vmap(lambda e, q, v, x, r: one_fitness(headv, c, ap, e, q, v, x, r))(env, qtab, vtab, init_obs, rngs))
    else:
      # per-scenario agent inits arrive as a 6th env input (leading dim scen);
      # the group's fixed agent argument is unused.
      def scen_fitness(headv, c, ap, env, qtab, vtab, init_obs, rngs, aps):
        return jax.vmap(lambda e, q, v, x, r, a: one_fitness(headv, c, a, e, q, v, x, r))(env, qtab, vtab, init_obs, rngs, aps)

      def fitness(headv, c, ap, *args):
        return jnp.mean(scen_fitness(headv, c, ap, *args))

    def popfitness(headvs, c, ap, *args):
      return jax.vmap(lambda hh: fitness(hh, c, ap, *args))(headvs)

    def popfitness_scen(headvs, c, ap, *args):  # (pop, scen); only used for term_reliability
      return jax.vmap(lambda hh: scen_fitness(hh, c, ap, *args))(headvs)

    def popfitness_rep(headvs, c, ap, env, qtab, vtab, init_obs, rngs, *aps):
      # diag: popfitness plus the raw validation curves (pop, scen, K).  The
      # curves are the inner scan's stacked output, a buffer the legacy
      # program materializes anyway, so exposing them leaves the fused
      # fitness/mean arithmetic (and the fits) bitwise unchanged; exposing the
      # per-scenario fitness itself does not (1-ulp FMA/fusion drift on CPU).
      # Per-replicate fitness is recomputed host-side from the curves.
      # aps: per-scenario agent inits (agent_init="per_scenario").
      def fit_rep(hh):
        if aps:
          f, v = jax.vmap(lambda e, q, v, x, rr, a: one_fitness(hh, c, a, e, q, v, x, rr, return_vals=True))(env, qtab, vtab, init_obs, rngs, aps[0])
        else:
          f, v = jax.vmap(lambda e, q, v, x, rr: one_fitness(hh, c, ap, e, q, v, x, rr, return_vals=True))(env, qtab, vtab, init_obs, rngs)
        return jnp.mean(f), v
      return jax.vmap(fit_rep)(headvs)
    ap = agents[gcfg["name"]]
    if diag:
      group_rep_fns[gcfg["name"]] = _program(popfitness_rep, ap)
    return _program(popfitness, ap), _program(fitness, ap), T, _program(popfitness_scen, ap)

  group_rep_fns = {}
  group_fns = {g["name"]: make_group_fitness(g) for g in groups}
  # Concurrent term dispatch (see _eval_terms).  ND_TERM_THREADS: "auto" (default) = on
  # for the CPU backend only (GPU programs share one stream and the serial order bounds
  # peak memory), "1" = on, "0" = off.  Bitwise identical either way.
  term_pool = _term_pool()

  # ---- resumable segment path (only used when fidelity options are on) ----
  def curve_fitness(vals):
    return objective.curve_fitness(vals, late_mode, stride=5, late_points=late_points,
                                   fill=-1.0, legacy_late=8, tail=25, temp=late_temp)

  def make_group_segment(gcfg):
    S, A, H = gcfg["num_states"], gcfg["num_actions"], gcfg["horizon"]
    ap_fixed = agents[gcfg["name"]]

    def mkenv(arrays):
      env = dict(arrays)
      env.update({"batch_size": B, "num_states": S, "num_actions": A, "horizon": H,
                  "obs_dim": arrays["embed"].shape[-1] + 1, "transition": None})
      return env

    def init_carry(init_obs, a, c):
      # a: per-scenario agent init (agent_init="per_scenario") or the fixed one
      es, obs = init_obs
      return (a, Adam.init(a), es, obs, compact_agent.initial_state(B, HID), _with_ce(c["rm"], B, a, A))

    def one_seg(headv, c, arrays, qtab, vtab, carry, rngs, offset, total):
      rp = with_head(headv, c)
      env = mkenv(arrays)
      env_step = mdps.Stepper(env)
      _soft_hard = make_zero_hidden_regret_soft_hard(env, qtab, vtab, A, HID, stride=4)
      _modal_returns = make_modal_returns(env, A, HID)

      def validation_fn(p):
        soft, hard = _soft_hard(p)
        mr = _modal_returns(p)
        modal = jnp.mean(jnp.array(vtab)[:, 0, :] - mr) / env["horizon"]
        return -(0.25 * soft + 0.25 * hard + 0.5 * modal)
      p0, os0, es, obs, h0, mem = carry
      return meta_train.scan_online_inner_updates_adam_curve(
          p0, os0, rp, mem, env_step, es, obs, h0, rngs, A, HID, 1e-2,
          validation_fn, y_cost=y_cost, z_cost=z_cost, inner_backprop=False,
          rule_impl=rule_impl, validation_stride=5, step_offset=offset, total_steps=total)

    # want_carry=False drops the (P,n,~13 MB at B=24) carry output so XLA
    # never materializes it (single-rung options, last SH rung).
    def pop_fresh(headvs, c, ap, arrays, qtab, vtab, init_obs, rngs, aps, total=None, want_carry=True):
      # headvs (P,Dsup); per-scenario inputs leading dim n; carry out (P,n,...)
      # aps: optional stacked per-scenario agent inits (leading dim n), shared by members
      if aps is None:
        def per_member(hv):
          return jax.vmap(lambda a, q, v, x, r: one_seg(hv, c, a, q, v, init_carry(x, ap, c), r, 0, total))(
              arrays, qtab, vtab, init_obs, rngs)
      else:
        def per_member(hv):
          return jax.vmap(lambda a, q, v, x, r, ag: one_seg(hv, c, a, q, v, init_carry(x, ag, c), r, 0, total))(
              arrays, qtab, vtab, init_obs, rngs, aps)
      cr, v = jax.vmap(per_member)(headvs)
      return (cr if want_carry else None), v

    def pop_resume(headvs, c, ap, arrays, qtab, vtab, carries, rngs, offset=None, total=None, want_carry=True):
      def per_member(hv, cr):
        return jax.vmap(lambda a, q, v, cc, r: one_seg(hv, c, a, q, v, cc, r, offset, total))(
            arrays, qtab, vtab, cr, rngs)
      cr, v = jax.vmap(per_member)(headvs, carries)
      return (cr if want_carry else None), v

    progs = {}  # one program per static (offset, total, want_carry)

    def fresh(headvs, arrays, qtab, vtab, init_obs, rngs, total, want_carry=True, aps=None):
      key = ("fresh", int(total), bool(want_carry))
      if key not in progs:
        progs[key] = _program(functools.partial(pop_fresh, total=int(total), want_carry=bool(want_carry)), ap_fixed)
      return progs[key](headvs, consts, ap_fixed, arrays, qtab, vtab, init_obs, rngs, aps)

    def resume(headvs, arrays, qtab, vtab, carries, rngs, offset, total, want_carry=True):
      key = ("resume", int(offset), int(total), bool(want_carry))
      if key not in progs:
        progs[key] = _program(functools.partial(pop_resume, offset=int(offset), total=int(total),
                                                want_carry=bool(want_carry)), ap_fixed)
      return progs[key](headvs, consts, ap_fixed, arrays, qtab, vtab, carries, rngs)

    pop_fitness_from_curves = jax.vmap(jax.vmap(curve_fitness))
    return (fresh, resume,
            jax.jit(lambda cv: jnp.mean(pop_fitness_from_curves(cv), axis=1)),
            jax.jit(pop_fitness_from_curves))  # (P, n) per-scenario, for term_reliability

  seg_fns = {g["name"]: make_group_segment(g) for g in groups}  # lazy jit: no cost unless used

  def stitch(prev_vals, new_vals, k_prev):
    # prev_vals (P,n,k_prev) from a run that validated its own last step;
    # mask that step unless the straight run would also validate it.
    if (k_prev - 1) % 5 != 0:
      prev_vals = prev_vals.copy(); prev_vals[..., k_prev - 1] = np.nan
    return np.concatenate([prev_vals, new_vals], axis=-1)

  def take(tree, idx):
    return jax.tree.map(lambda a: a[idx], tree)

  def chunked(fn, headvs, carries, *args):
    # fn(headvs_chunk, carries_chunk) -> (carry, vals); fixed width sh_chunk.
    P = int(headvs.shape[0])
    W = int(sh_chunk) if sh_chunk else P
    if W >= P and not sh_chunk:
      return fn(headvs, carries)
    outs_c, outs_v = [], []
    for s0 in range(0, P, W):
      idx = np.arange(s0, s0 + W).clip(max=P - 1)
      cr, v = fn(headvs[idx], None if carries is None else take(carries, idx))
      n = min(W, P - s0)
      outs_c.append(None if cr is None else jax.device_get(take(cr, np.arange(n)))); outs_v.append(np.array(v)[:n])
    cc = None if outs_c[0] is None else jax.tree.map(lambda *a: np.concatenate(a, 0), *outs_c)
    return cc, np.concatenate(outs_v, 0)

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
      crm = _with_ce(c["rm"], batch, cap, CA)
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
      return objective.curve_fitness(vals, late_mode, stride=5, late_points=late_points,
                                     fill=-1.0, legacy_late=8, tail=25, temp=late_temp)

    # cap_arg: optional per-rotation catch agent init (agent_init="per_scenario"),
    # appended to the catch inputs; it replaces the fixed agent argument.
    def catch_popfitness(headvs, c, cap, init_esobs, rngs, *cap_arg):
      a = cap_arg[0] if cap_arg else cap
      return jax.vmap(lambda hh: catch_one(hh, c, a, init_esobs, rngs))(headvs)

    def catch_fitness(headv, c, cap, init_esobs, rngs, *cap_arg):
      a = cap_arg[0] if cap_arg else cap
      return catch_one(headv, c, a, init_esobs, rngs)

    catch_fns = (_program(catch_popfitness, cap), _program(catch_fitness, cap))

    def make_catch_inputs(sd, init_seed=None):
      env1 = {"batch_size": batch, "rows": 8, "cols": 8, "num_actions": CA}
      keys = jax.random.split(jax.random.PRNGKey(sd), batch)
      es, obs, _, _ = catch_mod.reset(jax.random.PRNGKey(sd + 1), catch_mod.init(batch, 8, 8))
      out = ((es, obs), jax.random.split(jax.random.PRNGKey(sd + 2), (CATCH_K, 8)))
      if per_scen_init:
        out = out + (compact_agent.init_params(jax.random.PRNGKey(int(init_seed)), 64, CA, hidden=64,
                                               latent=8, rank=8, torso=(64,), key_dim=32, key_mode=3),)
      return out

    catch_val_inputs = make_catch_inputs(7777, init_seed=310 + seed)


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
          prm = _with_ce(c["rm"], batch, pap, PA)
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
          rawrate = objective.curve_fitness(vals, late_mode, stride=10, late_points=late_points,
                                            fill=0.0, legacy_late=6, tail=15, temp=late_temp)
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

  def scen_agents(g, gi, base, n=None):
    # per-scenario agent inits, shared by all members of a generation (CRN)
    seeds = [base + 7919 * gi + 104729 * s for s in range(scen_per_group if n is None else n)]
    return init_agents_for_group(g, seeds, hidden=hidden, obs_dim=obs_dim + 1)

  _gen_env_cache = {}

  def build_gen_envs(gen, seed_shift=0):
    # Env batches are a pure function of (rotate = gen // rotate_every, seed_shift):
    # build them once per rotation instead of every generation (host numpy
    # loops, q_tables, H2D copies).  Identical arrays; callers only read them.
    rotate = gen // rotate_every
    ckey = (rotate, seed_shift)
    if ckey in _gen_env_cache:
      return _gen_env_cache[ckey]
    _gen_env_cache.clear()
    out = {}
    for gi, g in enumerate(groups):
      # family_rotation (unified, P1b mechanism generalized to n_train_scen):
      # training instance i of group gi at rotation r is family
      # families[(i + (r + gi) * n_train_scen) % F].
      ns = group_train_scen.get(g["name"], n_train_scen)
      arrays, qtab, vtab, init_obs = make_group_batch(
          200000 + 917 * rotate + 13 * gi + seed * 7919 + seed_shift, g, ns, batch, families=families, chain_boost=min(rotate, 4),
          family_offset=(rotate + gi) * ns if family_rotation else 0)
      T = g["horizon"]
      rngs = jax.random.split(jax.random.PRNGKey(100000 + rotate * 31 + gi + seed_shift), (ns, K_gen, T))
      out[g["name"]] = (arrays, qtab, vtab, init_obs, rngs)
      if per_scen_init:
        out[g["name"]] += (scen_agents(g, gi, 500000 + 1009 * rotate + seed * 31 + seed_shift, ns),)
    _gen_env_cache[ckey] = out
    return out

  def gen_catch_inputs(gen):
    rotate = gen // rotate_every
    return make_catch_inputs(5000 + rotate * 13, init_seed=600000 + 1009 * rotate + seed * 31)

  # Fixed validation batches (heldout-ish within-run comparison) for center/elite tracking.
  val_envs = {}
  for gi, g in enumerate(groups):
    arrays, qtab, vtab, init_obs = make_group_batch(1000 + 13 * gi, g, scen_per_group, batch, families=families,
                                                    family_offset=gi * scen_per_group if family_rotation else 0)
    T = g["horizon"]
    rngs = jax.random.split(jax.random.PRNGKey(888 + gi), (scen_per_group, K, T))
    val_envs[g["name"]] = (arrays, qtab, vtab, init_obs, rngs)
    if per_scen_init:
      val_envs[g["name"]] += (scen_agents(g, gi, 900000 + seed * 31),)

  pixel_val_inputs = {pn: pixel_inputs_fn[pn](7777 + 31 * i) for i, pn in enumerate(pixel_envs)} if pixel_envs else None

  def gen_pixel_inputs(gen):
    rotate = gen // rotate_every
    return {pn: pixel_inputs_fn[pn](6000 + rotate * 17 + 31 * i) for i, pn in enumerate(pixel_envs)} if pixel_envs else None

  nterms = len(groups) + (1 if include_catch else 0) + len(pixel_envs)

  group_names = [g["name"] for g in groups]

  def _eval_terms(which, headv, envs, catch_inputs, pixel_inputs, rep=False, gwhich=None):
    # which: 0 = population program, 1 = single-member program (gwhich, if
    # given, overrides it for the MDP groups: 3 = per-scenario population).
    # With exact_engine all terms are dispatched before the single host fetch.
    # rep (diag only, which=0): group terms return (fits, (pop, scen, K) curves).
    return _run_calls(_term_calls(which, headv, envs, catch_inputs, pixel_inputs, rep, gwhich))

  def _term_calls(which, headv, envs, catch_inputs, pixel_inputs, rep=False, gwhich=None):
    calls = []
    for g in groups:
      fn = group_rep_fns[g["name"]] if rep else group_fns[g["name"]][which if gwhich is None else gwhich]
      calls.append(functools.partial(fn, headv, consts, agents[g["name"]], *envs[g["name"]]))
    if include_catch and catch_inputs is not None:
      calls.append(functools.partial(catch_fns[which], headv, consts, catch_agent, *catch_inputs))
    if pixel_envs and pixel_inputs is not None:
      for pname in pixel_envs:
        calls.append(functools.partial(pixel_fns[pname][which], headv, consts, pixel_agents[pname], *pixel_inputs[pname]))
    return calls

  def _run_calls(calls):
    sync = (lambda a: a) if exact_engine else jax.device_get
    if term_pool is not None and exact_engine and len(calls) > 1:
      # CPU: back-to-back dispatches execute one program at a time; dispatching each
      # term from its own thread runs the independent term programs concurrently (and
      # compiles them concurrently on first use).  Same executables, same inputs:
      # results are bitwise identical to the serial path.
      ctx = _thread_ctx()
      out = list(term_pool.map(lambda c: _in_ctx(ctx, lambda: jax.block_until_ready(c())), calls))
    else:
      out = [sync(c()) for c in calls]
    return jax.device_get(out)

  last_rel = [None]  # per-term reliability of the most recent generation (logging)

  def popfitness_by_group(headvs, envs, catch_inputs=None, pixel_inputs=None, rel=True):
    if term_reliability and rel:
      outs = _eval_terms(0, headvs, envs, catch_inputs, pixel_inputs, gwhich=3)
      ng = len(groups)
      ps = [np.array(o) for o in outs[:ng]]  # (pop, scen) per group
      last_rel[0] = np.array([objective.term_reliability(p) for p in ps] + [np.nan] * (len(outs) - ng))
      return np.stack([np.mean(p, axis=1) for p in ps] + [np.array(o) for o in outs[ng:]], axis=0)
    return np.stack([np.array(o) for o in _eval_terms(0, headvs, envs, catch_inputs, pixel_inputs)], axis=0)  # (nterms, pop)

  def fitness_by_group(headv, envs, catch_inputs=None, pixel_inputs=None):
    return np.array([float(o) for o in _eval_terms(1, headv, envs, catch_inputs, pixel_inputs)])

  def fitness_by_group_many(headvs, envs, catch_inputs=None, pixel_inputs=None):
    # several single-member evals (e.g. center and elite) dispatched together: with the
    # term pool every (member, term) program runs concurrently; values are bitwise those
    # of separate fitness_by_group calls (same programs, same inputs).
    calls = [_term_calls(1, h, envs, catch_inputs, pixel_inputs) for h in headvs]
    outs = _run_calls([c for cs in calls for c in cs])
    n = len(calls[0])
    return [np.array([float(o) for o in outs[i * n:(i + 1) * n]]) for i in range(len(headvs))]

  adv_ema = np.zeros(nterms)  # EMA of per-group validation fitness of the mean
  adv_initialized = False
  adv_ref = None        # per-term reference level (initial val fitness) for adv_scale_invariant
  floor_ref = None      # per-term start-rule val fitness for best_floor
  term_spread = None    # EMA of per-term population std (adv_scale_invariant)
  val_scale = None      # frozen gen-0 per-term population std (term_norm val combine)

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
    if adv_scale_invariant:
      ref = adv_ref if adv_ref is not None else ema
      w = objective.progress_weights(ema, ref, term_spread if term_spread is not None else np.ones(nterms), adv_eta)
    else:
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
    return jnp.array(norm_combine(pg, w), dtype=jnp.float32)

  def norm_combine(pg, w, update_stats=True):
    # pg (nterms, P).  Shared by the default path and the segment/SH path:
    # update_stats=False (SH rungs > 0) standardizes over the active members
    # only, without touching the running spread / frozen val scale.
    nonlocal term_spread, val_scale
    if update_stats and (term_norm or term_reliability or adv_scale_invariant):
      sd = np.std(pg, axis=1) + 1e-12
      term_spread = sd if term_spread is None else 0.8 * term_spread + 0.2 * sd
      if val_scale is None:
        # floor guards a (near-)constant term from blowing up the val combine
        val_scale = np.maximum(sd, 1e-2 * np.median(sd))
    if term_reliability:
      w = objective.reliability_weights(w, last_rel[0], default=reliability_default)
    if term_norm:
      pg = objective.standardize_terms(pg, term_norm)
    if group_agg is not None:
      return objective.aggregate_terms(pg, w, group_agg, group_agg_temp)
    return combine(pg, w)

  def val_combine(fg, w):
    # single-candidate validation combine.  With term_norm, terms are put on the
    # frozen gen-0 population scale so the center/elite comparison is not
    # dominated by catch/pixel.
    if term_norm and val_scale is not None:
      return float(combine(fg / val_scale, w))
    return float(combine(fg, w))

  diag_last = {}

  _curve_fit_dev = jax.jit(jax.vmap(curve_fitness))

  def _curve_fit(v):
    # host (float64) twin of one_fitness's curve aggregate; v: (..., K) curves.
    if late_mode != "legacy":
      # non-legacy late statistics: the program's own aggregate (float32) per curve
      v = np.asarray(v)
      return np.asarray(_curve_fit_dev(jnp.asarray(v.reshape(-1, v.shape[-1]))), dtype=np.float64).reshape(v.shape[:-1])
    v = np.asarray(v, dtype=np.float64)
    late = v[..., -8:]
    latemin = np.min(np.where(np.isfinite(late), late, -1.0), axis=-1)
    return 0.25 * np.nanmean(v, axis=-1) + 0.35 * np.nanmean(v[..., -25:], axis=-1) + 0.40 * latemin

  def full_popfitness_rep(headvs, envs, catch_inputs=None, w=None, pixel_inputs=None):
    # diag twin of full_popfitness: identical fits; stashes per-term values and
    # group replicates in diag_last for the host-side instruments.
    outs = _eval_terms(0, headvs, envs, catch_inputs, pixel_inputs, rep=True)
    ng = len(groups)
    reps = np.stack([_curve_fit(np.array(o[1])) for o in outs[:ng]], axis=0)  # (ngroups, pop, scen)
    pg = np.stack([np.array(o[0]) for o in outs[:ng]] + [np.array(o) for o in outs[ng:]], axis=0)
    if w is None:
      w = np.full(nterms, 1.0 / nterms)
    diag_last.update(pg=pg, reps=reps)
    if term_reliability:
      last_rel[0] = np.array([objective.term_reliability(r) for r in reps] + [np.nan] * (len(outs) - ng))
    return jnp.array(norm_combine(pg, w), dtype=jnp.float32)

  def val_pair_by_group(a, b):
    # center/elite validation evals as one 2-member population call per term.
    # rel=False: a 2-member population has no reliability (NaN); keep the generation's.
    pg = popfitness_by_group(head_in(np.stack([a, b])), val_envs,
                             catch_val_inputs if include_catch else None, pixel_val_inputs, rel=False)
    return np.array([float(v) for v in pg[:, 0]]), np.array([float(v) for v in pg[:, 1]])

  def full_fitness(headv, envs, catch_inputs=None, w=None, pixel_inputs=None):
    fg = fitness_by_group(headv, envs, catch_inputs, pixel_inputs)
    if w is None:
      w = np.full(nterms, 1.0 / nterms)
    return val_combine(fg, w), fg

  def extra_popfitness(headvs, catch_inputs=None, pixel_inputs=None):
    out = []
    if include_catch and catch_inputs is not None:
      out.append(np.array(catch_fns[0](headvs, consts, catch_agent, *catch_inputs)))
    if pixel_envs and pixel_inputs is not None:
      for pname in pixel_envs:
        out.append(np.array(pixel_fns[pname][0](headvs, consts, pixel_agents[pname], *pixel_inputs[pname])))
    return out

  def evaluate_generation(x, envs, w=None, catch_inputs=None, pixel_inputs=None):
    """Rank a population of D-dim CMA vectors.  Returns (order best-first,
    fits, info).  `fits` is each member's combined fitness at the highest
    fidelity it reached."""
    headvs = head_in(x)
    P = int(headvs.shape[0])
    if not fidelity_opts:
      fits = np.array((full_popfitness_rep if diag else full_popfitness)(headvs, envs, catch_inputs, w=w, pixel_inputs=pixel_inputs))
      return np.argsort(fits)[::-1], fits, {"member_steps": P * K, "rung": np.zeros(P, int)}
    if w is None:
      w = np.full(nterms, 1.0 / nterms)
    sched = sh_schedule or ((K_gen, 1.0),)
    extra = extra_popfitness(headvs, catch_inputs, pixel_inputs)
    multi = len(sched) > 1
    state = {}
    rows = []
    k0 = sched[0][0]
    rel = []
    reps = []  # diag: rung-0 per-scenario fitness per group
    for g in groups:
      arrays, qtab, vtab, init_obs, rngs = envs[g["name"]][:5]
      akw = {"aps": envs[g["name"]][5]} if per_scen_init else {}
      fresh, _, fitfn, fitscen = seg_fns[g["name"]]
      carry, vals = chunked(lambda h, _c: fresh(h, arrays, qtab, vtab, init_obs, rngs[:, :k0], k0, multi, **akw), headvs, None)
      if term_reliability:
        ps = np.array(fitscen(vals))
        rel.append(objective.term_reliability(ps))
        rows.append(np.mean(ps, axis=1))
      else:
        rows.append(np.array(fitfn(vals)))
      if diag:
        reps.append(np.asarray(fitscen(vals), dtype=np.float64))
      if multi:
        state[g["name"]] = (jax.device_get(carry), np.array(vals))
      del carry
    if term_reliability:
      last_rel[0] = np.array(rel + [np.nan] * len(extra))
    if diag:  # diag instruments see the rung-0 (all-member) evaluation
      diag_last.update(pg=np.stack(rows + extra, axis=0), reps=np.stack(reps, axis=0))
    fits = norm_combine(np.stack(rows + extra, axis=0), w)
    rung = np.zeros(P, int)
    act = np.arange(P)
    member_steps = P * k0
    for r in range(1, len(sched)):
      kprev, (kr, frac) = sched[r - 1][0], sched[r]
      n_keep = max(1, int(np.ceil(frac * P)))
      keep = act[np.argsort(fits[act])[::-1][:n_keep]]
      pos = np.array([int(np.where(act == m)[0][0]) for m in keep])
      sub = headvs[keep]
      rows = []
      for g in groups:
        arrays, qtab, vtab, init_obs, rngs = envs[g["name"]][:5]
        _, resume, fitfn, fitscen = seg_fns[g["name"]]
        carry_h, vals_h = state[g["name"]]
        more = r + 1 < len(sched)
        carry, vals = chunked(lambda h, c: resume(h, arrays, qtab, vtab, c, rngs[:, kprev:kr], kprev, kr, more),
                              sub, take(carry_h, pos))
        full = stitch(vals_h[pos], np.array(vals), kprev)
        if term_reliability:
          rows.append(np.mean(np.array(fitscen(jnp.array(full))), axis=1))
        else:
          rows.append(np.array(fitfn(jnp.array(full))))
        state[g["name"]] = (jax.device_get(carry) if more else None, full)
        del carry
      ex = [e[keep] for e in extra]
      fits = fits.copy()
      fits[keep] = norm_combine(np.stack(rows + ex, axis=0), w, update_stats=False)
      rung[keep] = r
      act = keep
      member_steps += n_keep * (kr - kprev)
    order = np.lexsort((-fits, -rung))
    return order, fits, {"member_steps": member_steps, "rung": rung}

  if eval_hook is not None:
    # Bench affordance.  Every callable here takes D-dim CMA vectors (as `flat0`)
    # and supplies the run's consts/agents itself; `head_in` maps CMA vectors to
    # the program-side head layout if raw programs are needed.
    def _hv(h):
      return head_in(np.asarray(h))

    def _api_seg(fns):
      fresh, resume, fitfn, fitscen = fns
      return (lambda h, *a, **k: fresh(_hv(h), *a, **k), lambda h, *a, **k: resume(_hv(h), *a, **k), fitfn, fitscen)

    def _api_group(name):
      return tuple(functools.partial(lambda f, h, *a: f(_hv(h), consts, agents[name], *a), f)
                   for f in group_fns[name][:2]) + (group_fns[name][2],) + tuple(
          functools.partial(lambda f, h, *a: f(_hv(h), consts, agents[name], *a), f) for f in group_fns[name][3:])

    def _api_catch():
      return tuple(functools.partial(lambda f, h, *a: f(_hv(h), consts, catch_agent, *a), f) for f in catch_fns)
    return eval_hook({"evaluate": evaluate_generation, "build_gen_envs": build_gen_envs,
                      "val_envs": val_envs, "flat0": np.array(flat0), "D": D, "head_in": head_in,
                      "full_popfitness": lambda h, *a, **k: full_popfitness(_hv(h), *a, **k),
                      "seg_fns": {n: _api_seg(f) for n, f in seg_fns.items()},
                      "group_fns": {n: _api_group(n) for n in group_fns},
                      "K_gen": K_gen, "n_train_scen": n_train_scen, "group_train_scen": dict(group_train_scen),
                      "norm_combine": norm_combine, "catch_fns": _api_catch() if include_catch else None,
                      "gen_catch_inputs": gen_catch_inputs if include_catch else None,
                      "catch_val_inputs": catch_val_inputs if include_catch else None})

  mean = np.array(flat0, dtype=np.float64); sigma = float(sigma0); C = np.eye(D)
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
  gen0 = 0
  t_lim0 = t0  # time_limit is per invocation; t0 (elapsed/trace "t") is cumulative across resumes
  if resume_state is not None:
    st = resume_state.get("cma_state", resume_state)
    if "mean" not in st:
      raise ValueError("resume_state has no cma_state (snapshot taken with save_cma_state=False?)")
    if np.shape(st["mean"]) != (D,):
      raise ValueError("resume_state dim %s != search dim %d" % (np.shape(st["mean"]), D))
    mean = np.array(st["mean"], dtype=np.float64); C = np.array(st["C"], dtype=np.float64)
    sigma = float(st["sigma"]); ps = np.array(st["ps"], dtype=np.float64); pc = np.array(st["pc"], dtype=np.float64)
    rng.bit_generator.state = st["rng"]
    gen0 = int(st["gen"])
    adv_ema = np.array(st["adv_ema"]); adv_initialized = bool(st["adv_initialized"])
    best = st["best"]; bestmean = np.array(st["bestmean"], dtype=np.float64); hist = list(st["hist"])
    center_fg = None if st["center_fg"] is None else np.array(st["center_fg"])
    # objective-flag running statistics (present only if they were set)
    adv_ref = None if st.get("adv_ref") is None else np.array(st["adv_ref"])
    floor_ref = None if st.get("floor_ref") is None else np.array(st["floor_ref"])
    term_spread = None if st.get("term_spread") is None else np.array(st["term_spread"])
    val_scale = None if st.get("val_scale") is None else np.array(st["val_scale"])
    last_rel[0] = None if st.get("last_rel") is None else np.array(st["last_rel"])
    t0 = time.time() - float(st.get("t_elapsed", 0.0))
    if log:
      print("resume groups cma dim", D, "pop", pop, "at gen", gen0, "sigma", round(sigma, 4),
            "best", round(float(best), 4), flush=True)
  elif log or adversarial or best_floor is not None:
    if log:
      print("compile groups cma dim", D, "pop", pop, "groups", len(groups),
            "scen/group", scen_per_group, flush=True)
    if batch_val_evals:
      init_fg = val_pair_by_group(mean, mean)[0]
      initv = val_combine(init_fg, np.full(nterms, 1.0 / nterms))
    else:
      initv, init_fg = full_fitness(head_in(mean), val_envs, catch_val_inputs if include_catch else None, pixel_inputs=pixel_val_inputs)
    center_fg = init_fg  # per-term val fitness of the current mean (E1 reuse)
    if log:
      print("initial", initv, flush=True)
    if adversarial:
      adv_ema = init_fg.copy(); adv_initialized = True
      if adv_scale_invariant:
        adv_ref = init_fg.copy()
    if best_floor is not None:
      floor_ref = np.array(init_fg, dtype=np.float64)

  next_gen = gen0
  diag_tail = []  # diag: last 3 generations of (y, within-gen z-scored fits)
  diag_rows = []
  if diag and resume_state is not None:
    diag_tail = [(np.array(a), np.array(b)) for a, b in resume_state.get("cma_state", resume_state).get("diag_tail", [])]

  def _floor_ok(fg):
    # best_floor eligibility (always True when best_floor is None: the legacy choice)
    if best_floor is None or floor_ref is None:
      return True
    fg = np.asarray(fg, dtype=np.float64)
    sc = val_scale if val_scale is not None else (term_spread if term_spread is not None else np.ones_like(fg))
    ok = bool(np.all((fg - floor_ref) / np.asarray(sc, np.float64) >= -float(best_floor)))
    if not ok and log:
      print("   best_floor: candidate rejected, worst term z", round(float(np.min((fg - floor_ref) / sc)), 3), flush=True)
    return ok

  def cma_state():
    st = {"mean": mean.copy(), "C": np.array(C), "sigma": sigma, "ps": ps.copy(), "pc": np.array(pc),
          "rng": rng.bit_generator.state, "gen": next_gen, "adv_ema": np.array(adv_ema),
          "adv_initialized": adv_initialized, "best": best, "bestmean": bestmean.copy(),
          "hist": list(hist), "center_fg": None if center_fg is None else np.array(center_fg),
          "t_elapsed": time.time() - t0, "D": D, "pop": pop, "seed": seed}
    if diag:
      st["diag_tail"] = [(a.copy(), b.copy()) for a, b in diag_tail]
    for k_, v_ in (("adv_ref", adv_ref), ("term_spread", term_spread), ("val_scale", val_scale), ("last_rel", last_rel[0]),
                 ("floor_ref", floor_ref)):
      if v_ is not None:  # objective-flag statistics, needed for an exact resume
        st[k_] = np.array(v_)
    return st

  def snapshot(final=False):
    snap = {"rule": jax.device_get(with_head(head_in(mean), consts)), "best_rule": jax.device_get(with_head(head_in(bestmean), consts)),
            "initial_rule": jax.device_get(base_rule), "agents": jax.device_get(agents),
            "config": dict(B=B, K=K, HID=HID, groups=[g["name"] for g in groups]),
            "memconfig": dict(memconfig)} | ({"objective": objective_flags} if objective_flags else {})
    if _meta0 is not None:
      snap["meta"] = lineage.snapshot_meta(_meta0, len(hist), hist, best, snap["rule"], time.time() - t0, final)
    if save_cma_state:
      snap["cma_state"] = cma_state()
    return snap

  def _rel(F):
    # F: (pop, n) per-replicate values of one term.  Two-way ANOVA without
    # replication (replicate main effect = CRN common mode removed):
    # sig_e2 = member x replicate interaction variance per unit, sig_s2 =
    # between-member signal variance, r2 = sig_e2/sig_s2, rho = n/(n+r2)
    # (reliability of the n-replicate mean), sh = Spearman-Brown split-half.
    P_, n = F.shape
    if n < 2 or P_ < 3:
      return np.nan, np.nan, np.nan, np.nan, np.nan
    R = F - F.mean(axis=0, keepdims=True)
    m = R.mean(axis=1)
    e = R - m[:, None]
    sig_e2 = float(np.sum(e ** 2) / ((P_ - 1) * (n - 1)))
    vm = float(np.var(m, ddof=1))
    sig_s2 = vm - sig_e2 / n
    r2 = sig_e2 / sig_s2 if sig_s2 > 0 else np.inf
    rho = 1.0 - (sig_e2 / n) / vm if vm > 0 else np.nan
    a, b = F[:, 0::2].mean(axis=1), F[:, 1::2].mean(axis=1)
    if np.std(a) > 0 and np.std(b) > 0:
      rh = float(np.corrcoef(a, b)[0, 1]); sh = 2.0 * rh / (1.0 + rh) if rh > -1 else np.nan
    else:
      sh = np.nan
    return sig_e2, sig_s2, r2, rho, sh

  def _ridge(Y, f):
    # dual-form ridge, lambda = mean ||y||^2 (~D): g = Y^T (Y Y^T + lam I)^-1 f
    G = Y @ Y.T
    lam = float(np.trace(G) / max(1, G.shape[0]))
    return Y.T @ np.linalg.solve(G + lam * np.eye(G.shape[0]), f)

  def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan

  def diag_record(gen, x, y, fits, w, yw, ps_prev, sigma_prev, t_gen):
    # Host-only: reads optimizer state, never mutates it, never touches rng.
    nonlocal diag_tail
    pg = diag_last["pg"]; reps = diag_last["reps"]
    ng, nrep = reps.shape[0], reps.shape[2]
    wv = np.full(nterms, 1.0 / nterms) if w is None else np.asarray(w)
    rel = np.array([_rel(np.asarray(reps[t], dtype=np.float64)) for t in range(ng)])  # (ng, 5)
    noise = float(np.sum(wv[:ng] ** 2 * rel[:, 0] / nrep))
    vf = float(np.var(np.asarray(fits, dtype=np.float64), ddof=1))
    rho_all = 1.0 - noise / vf if vf > 0 else np.nan  # replicated (group) noise only: upper bound with catch/pixel
    vg = float(np.var(np.sum(wv[:ng, None] * np.asarray(pg[:ng], dtype=np.float64), axis=0), ddof=1))
    rho_grp = 1.0 - noise / vg if vg > 0 else np.nan  # reliability of the group (MDP) part of the index alone
    f64 = np.asarray(fits, dtype=np.float64)
    fz = (f64 - f64.mean()) / (f64.std() + 1e-12)
    diag_tail = (diag_tail + [(np.array(y), fz)])[-3:]
    Y = np.concatenate([a for a, _ in diag_tail]); F = np.concatenate([b for _, b in diag_tail])
    g_all = _ridge(Y, F)
    ga, gb = _ridge(Y[0::2], F[0::2]), _ridge(Y[1::2], F[1::2])
    # null CSA: E||ps|| under random selection from ps=0 at gen 0 ~ chiN*sqrt(1-(1-cs)^(2(g+1)))
    k = np.arange(gen + 1)
    lsn = np.log(float(sigma0)) + np.sum((cs / ds) * (np.sqrt(1.0 - (1.0 - cs) ** (2 * (k + 1))) - 1.0))
    ps_null1 = np.sqrt((1.0 - cs) ** 2 * float(ps_prev @ ps_prev) + cs * (2.0 - cs) * D)
    rotate = gen // rotate_every
    row = {"gen": gen, "rotate": rotate, "seed": seed,
           "group_env_seed": np.array([200000 + 917 * rotate + 13 * gi + seed * 7919 for gi in range(ng)]),
           "group_rng_seed": np.array([100000 + rotate * 31 + gi for gi in range(ng)]),
           "catch_seed": 5000 + rotate * 13 if include_catch else -1,
           "x": np.asarray(x, dtype=np.float32), "fits": np.asarray(fits), "term_fits": np.asarray(pg),
           "reps": np.asarray(reps), "w": wv,
           "sig_e2_t": rel[:, 0], "sig_s2_t": rel[:, 1], "r2_t": rel[:, 2], "rho_t": rel[:, 3], "splithalf_t": rel[:, 4],
           "rho": rho_all, "lam_rho_over_D": pop * rho_all / D, "rho_groups": rho_grp,
           "C_minus_I_fro": float(np.linalg.norm(C - np.eye(D))), "sigma": sigma, "sigma_prev": sigma_prev,
           "ps_over_chiN": float(np.linalg.norm(ps) / chiN), "sigma_null": float(np.exp(lsn)),
           "sigma_null_1step": float(sigma_prev * np.exp((cs / ds) * (ps_null1 / chiN - 1.0))),
           "ridge_norm": float(np.linalg.norm(g_all)), "ridge_splithalf_cos": _cos(ga, gb),
           "ridge_step_cos": _cos(g_all, yw), "ridge_rows": int(Y.shape[0]), "t_gen": t_gen}
    diag_rows.append(row)
    if log:
      print("   diag gen", gen, "rho", round(rho_all, 3), "rho_grp", round(rho_grp, 3), "lrho/D", round(pop * rho_all / D, 4),
            "r2_t", np.round(rel[:, 2], 2), "ridge_shcos", round(row["ridge_splithalf_cos"], 3),
            "sigma/null", round(sigma / row["sigma_null"], 3), "|C-I|", round(row["C_minus_I_fro"], 5), flush=True)
    if out_path:
      np.savez(out_path + (".diag.npz" if gen0 == 0 else ".diag.g%04d.npz" % gen0), **diag_stack())

  def diag_stack():
    if not diag_rows:
      return {}
    return {k: np.stack([np.asarray(r[k]) for r in diag_rows]) for k in diag_rows[0]}

  for gen in range(gen0, iters):
    if diag:
      t_gen0 = time.time(); ps_prev = ps; sigma_prev = sigma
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
    order, fits, _einfo = evaluate_generation(x, gen_envs, w, gen_catch_inputs(gen) if include_catch else None, gen_pixel_inputs(gen))
    sel = order[:mu]
    yw = np.sum(weights[:, None] * y[sel], axis=0)
    mean = mean + sigma * yw
    invsqrtC = (eigvecs * (1.0 / np.sqrt(eigval))) @ eigvecs.T
    ps = (1.0 - cs) * ps + np.sqrt(cs * (2.0 - cs) * mueff) * (invsqrtC @ yw)
    hs = (np.linalg.norm(ps) / np.sqrt(1.0 - (1.0 - cs) ** (2 * (gen + 1))) / chiN) < (1.4 + 2.0 / (D + 1))
    pc = (1.0 - cc) * pc + (np.sqrt(cc * (2.0 - cc) * mueff) * yw if hs else 0.0)
    artmp = y[sel]
    C = (1.0 - c1 - cmu * np.sum(weights)) * C + c1 * np.outer(pc, pc) + cmu * (artmp.T @ (weights[:, None] * artmp))
    sigma *= np.exp((cs / ds) * (np.linalg.norm(ps) / chiN - 1.0)); sigma = float(np.clip(sigma, 1e-3, 1.0))
    guard = (guard_every <= 1) or (gen % guard_every == 0) or (gen == iters - 1)
    if guard:
      if batch_val_evals:
        center_fg, elite_fg = val_pair_by_group(mean, x[order[0]])
        wu = np.full(nterms, 1.0 / nterms)
        center, elite = val_combine(center_fg, wu), val_combine(elite_fg, wu)
      elif term_pool is not None and exact_engine:
        center_fg, elite_fg = fitness_by_group_many([head_in(mean), head_in(x[order[0]])], val_envs,
                                                    catch_val_inputs if include_catch else None, pixel_val_inputs)
        wu = np.full(nterms, 1.0 / nterms)
        center, elite = val_combine(center_fg, wu), val_combine(elite_fg, wu)
      else:
        center, center_fg = full_fitness(head_in(mean), val_envs, catch_val_inputs if include_catch else None, pixel_inputs=pixel_val_inputs)
        elite, elite_fg = full_fitness(head_in(x[order[0]]), val_envs, catch_val_inputs if include_catch else None, pixel_inputs=pixel_val_inputs)
      hist.append(center)
      if elite > best and _floor_ok(elite_fg):
        best = elite; bestmean = x[order[0]].copy()
      if center > best and _floor_ok(center_fg):
        best = center; bestmean = mean.copy()
    else:
      # no val eval of the new mean this generation: the adversarial weights
      # must recompute it next generation (E1 reuse needs an eval of this mean)
      center = elite = None; center_fg = None
    next_gen = gen + 1
    if trace is not None:
      trace.append({"mean": mean.copy(), "sigma": sigma, "fits": np.array(fits), "w": None if w is None else np.array(w),
                    "center": center, "center_fg": None if center_fg is None else np.array(center_fg), "elite": elite,
                    "t": time.time() - t0})
    if diag:
      diag_record(gen, x, y, fits, w, yw, ps_prev, sigma_prev, time.time() - t_gen0)
    if guard and log and gen in (0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200):
      print(gen, "center", round(center, 4), "eliteval", round(elite, 4),
            "trainmax", round(float(fits[order[0]]), 4),
            "meanfit", round(float(np.mean(fits)), 4), "sigma", round(sigma, 4),
            "best", round(best, 4), "elapsed", round(time.time() - t0, 1), flush=True)
      if adversarial:
        print("   advw", np.round(adv_weights(center_fg, update_ema=False), 3), flush=True)
      if term_reliability and last_rel[0] is not None:
        print("   termrel", np.round(last_rel[0], 3), flush=True)
    if (gen + 1) % 20 == 0 and out_path:
      pickle.dump(snapshot(), open(out_path, "wb"))
    if time_limit and time.time() - t_lim0 > time_limit:
      break
  if out_path:
    pickle.dump(snapshot(final=True), open(out_path, "wb"))
  info = {"hist": hist, "best": best, "seconds": time.time() - t0}
  if diag:
    info["diag"] = diag_stack()
  return snapshot(final=True), info
