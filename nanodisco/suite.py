"""Compile-once deployment benchmark suite (multi-seed, batched validation).

Drop-in replacement for looping bench/nanodisco_pixel_bench.run_bench over seeds
and artifacts.  Per (env, shape, architecture flags) ONE jitted program is built
and cached at module level; everything that varies between calls is an argument:

  * rule params (P1, exact=False): array leaves are jit arguments; only
    non-array artifact flags (e.g. _contrast_dir / _dirscale) are static and
    part of the cache key, so artifacts of one architecture share a program.
  * seeds (P3): per-seed initial agent/memory/env state and RNG streams are
    built exactly as run_bench builds them (eagerly), stacked, and run inside
    the one program (lax.map when exact, vmap axis "seed" otherwise).
  * validation (P2): the inner scan only snapshots params at the validation
    indices; ONE vmapped greedy evaluation scores all (seed, snapshot) pairs
    after the scan.  No lax.cond in the training loop.
  * env data tables (MNISTBandit images/labels, ~47 MB) are arguments, not
    HLO constants.
  * reset_cond (default "auto"): gymnax auto-reset behind a batch-level
    lax.cond(any(done)) instead of reset_env on every lane every step
    (skipped for float-physics classic-control envs, see CONTINUOUS_DYNAMICS).
  * exact=True (default) closes over the rule and maps seeds sequentially,
    which is bitwise identical to the legacy per-seed run_bench on CPU;
    exact=False is the rule-as-argument / vmapped-seed path for GPU.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import time

import numpy as np
import jax
import jax.numpy as jnp

from nanodisco import agent as compact_agent, meta_train, pixelenvs, rule_episodic
from nanodisco.core import Adam

_ENVS = {}
_PROGRAMS = {}
_COMPILED = {}
_STATS = {"compiles": 0, "compile_s": 0.0}
# gymnax envs with float physics: reset_cond="auto" keeps the legacy per-lane
# select there (cond-gated reset is not bitwise for Acrobot-v1 on CPU).
CONTINUOUS_DYNAMICS = frozenset({"CartPole-v1", "Acrobot-v1", "MountainCar-v0", "MountainCarContinuous-v0",
                                 "Pendulum-v1"})


def _is_array(x):
  return isinstance(x, (jax.Array, np.ndarray)) or hasattr(x, "shape")


def split_rule(rp):
  """(array leaves as a dict pytree, hashable tuple of static non-array entries)."""
  dyn, static = {}, []
  for k, v in rp.items():
    if isinstance(v, dict) or _is_array(v):
      dyn[k] = v
    else:
      static.append((k, v))
  return dyn, tuple(sorted(static))


def _arch_flags():
  re = rule_episodic
  # CE constants are read at trace time and change no argument shapes, and
  # apply_artifact_arch may switch them per artifact (R33): they must key the cache.
  return (re.TOPK, re.ACCUM_WRITE, re.ITER_READS, re.KEY_EMA, re.CONTRAST_DIR,
          os.environ.get("ND_DIRSCALE", "1.0"),
          (getattr(re, "CE_DESC", "key"), getattr(re, "CE_DIAG", False), getattr(re, "CE_LEAD_BITS", False)),
          tuple(getattr(re, k, None) for k in ("CE_PLAN", "CE_SLOTS", "CE_THETA", "CE_H", "CE_SWEEPS", "CE_ALPHA", "CE_FAST", "CE_WARM")))


def _gym(env_name):
  if env_name not in _ENVS:
    import gymnax
    try:
      _ENVS[env_name] = gymnax.make(env_name)
    except Exception as ex:  # same loud, attributable message as pixelenvs.make_env
      raise ValueError(f"env {env_name!r} unavailable in installed gymnax ({type(ex).__name__}: {ex})") from ex
  return _ENVS[env_name]


def _fingerprint(tree):
  h = hashlib.sha1()
  for x in jax.tree.leaves(tree):
    a = np.asarray(x)
    h.update(str((a.shape, a.dtype)).encode()); h.update(a.tobytes())
  return h.hexdigest()


def _program(env_name, batch, horizon, inner_steps, eval_stride, hidden, static_rule, reset_cond,
             key_cfg, exact_rule=None, val_chunk=400):
  """One jitted suite program per env/shape/architecture.

  exact_rule=None (fast mode): rule arrays are arguments (compile once, reuse
    across artifacts) and seeds are vmapped.
  exact_rule=<rule arrays> (exact mode): rule arrays are closed over as
    constants and seeds run through lax.map, reproducing the legacy per-seed
    run_bench numerics bitwise on CPU (XLA constant-folds rule expressions and
    vmap batching changes kernel choice; both perturb float rounding, which the
    chaotic inner RL amplifies).  Still one compile per (env, artifact) for all
    seeds, and batched snapshot validation.
  """
  fp = None if exact_rule is None else _fingerprint(exact_rule)
  key = (env_name, batch, horizon, inner_steps, eval_stride, hidden, static_rule, reset_cond, key_cfg,
         val_chunk, fp, _arch_flags())
  if key in _PROGRAMS:
    return _PROGRAMS[key]
  exact = exact_rule is not None
  g = _gym(env_name)
  tenv = pixelenvs.make_env(env_name, batch, horizon, reset_cond=reset_cond,
                            reset_axes=() if exact else ("seed",), _gymnax_env=g)
  eenv = pixelenvs.make_env(env_name, 32, horizon, reset_cond=reset_cond,
                            reset_axes=("snap",) if exact else ("seed", "snap"), _gymnax_env=g)
  A = tenv["num_actions"]
  static_rule = dict(static_rule)

  def train_one(rule_dyn, tables, agent, mem, carry, obs, h, rngs):
    _, step = tenv["bind"](tables)
    rp = dict(rule_dyn) | static_rule
    _, snaps = meta_train.scan_online_inner_updates_adam_snapshots(
        agent, Adam.init(agent), rp, mem, step, carry, obs, h, rngs, A, hidden, 1e-2,
        y_cost=0.0, z_cost=0.0, rule_impl=rule_episodic, validation_stride=eval_stride)
    return snaps

  def program(rule_dyn, tables, agent, mem, carry, obs, h, rngs, eval_seeds):
    # eval_seeds: [S] int32, the per-seed eval stream (reset key eval_seed, step
    # keys from eval_seed + 1), traced so one program serves the legacy fixed key
    # (999 for every seed) and protocol A's fresh per-seed keys.  Integer key
    # derivation is exact, so a traced seed gives the constant-key bits.
    reset, step = eenv["bind"](tables)
    ev = pixelenvs.probe_eval_fn(dict(eenv, reset=reset, step=step), hidden, A, val_chunk, greedy=True)
    per_seed = lambda s, e: jax.vmap(lambda p: ev(p, e), axis_name="snap")(s)
    if exact:
      snaps = jax.lax.map(lambda xs: train_one(exact_rule, tables, *xs), (agent, mem, carry, obs, h, rngs))
      return jax.lax.map(lambda xs: per_seed(*xs), (snaps, eval_seeds))
    snaps = jax.vmap(train_one, in_axes=(None, None, 0, 0, 0, 0, 0, 0), axis_name="seed")(
        rule_dyn, tables, agent, mem, carry, obs, h, rngs)
    return jax.vmap(per_seed, axis_name="seed")(snaps, eval_seeds)

  prog = jax.jit(program)
  _PROGRAMS[key] = (prog, tenv, eenv)
  return _PROGRAMS[key]


def _seed_inputs(tenv, seed, inner_steps, batch, horizon, hidden, memconfig, key_src, key_center):
  """Exactly the per-seed initial state run_bench builds (eagerly, same ops)."""
  agent = compact_agent.init_params(jax.random.PRNGKey(500 + seed), tenv["obs_dim"], tenv["num_actions"],
                                    hidden=hidden, latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3,
                                    key_src=key_src, key_center=key_center)
  mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                     value_dim=memconfig["value_dim"], slots=memconfig["slots"],
                                     **rule_episodic.ce_memconfig(agent, tenv["num_actions"]))
  carry, obs = tenv["reset"](jax.random.PRNGKey(1000 + seed))
  h = compact_agent.initial_state(batch, hidden)
  rngs = jax.random.split(jax.random.PRNGKey(42 + seed), (inner_steps, horizon))
  return agent, mem, carry, obs, h, rngs


def default_exact():
  """Execution mode for the deploy-suite callers (final_bench, protocol_a, wave_pixel_probe,
  pixel_multiseed).  ND_SUITE_FAST=1 -> fast (False), =0 -> exact (True).  Unset: exact on CPU
  (bitwise == run_bench, and as fast), fast on GPU (T4: 2.74x warm wall, max |final diff|
  0.053, per-seed curves differ by rounding, seed distribution unchanged; throughput_log §45).
  Compare rules only within one mode: protocol_a records the mode and warns on mixed pairs."""
  v = os.environ.get("ND_SUITE_FAST", "")
  if v in ("0", "1"):
    return v == "0"
  return jax.default_backend() == "cpu"


def run_bench_seeds(env_name, artifact="artifacts/nanodisco_rule_v2.pkl", seeds=(0,), inner_steps=400,
                    batch=32, horizon=20, eval_stride=25, key_src="obs", key_center=False,
                    reset_cond="auto", exact=True, timings=None, eval_seeds=None):
  """run_bench for several seeds in one compiled program.

  exact=True (default) reproduces run_bench(seed=s) curves bitwise on CPU (see
  _program): one compile per (env, artifact), seeds via lax.map.  On CPU it is
  as fast as the fast path.  exact=False: rule-as-argument (one compile per env
  reused across artifacts) + vmapped seeds -- for GPU, where the seed batch
  fills the device; equal up to float rounding, which the inner RL amplifies,
  so per-seed curves differ while the distribution over seeds is unchanged.
  reset_cond: gymnax auto-reset behind lax.cond(any(done)).  Bitwise on the
  discrete MinAtar/bsuite/misc envs (every seed curve checked); on classic
  control (float rk4/Euler dynamics) the different fusion around step_env can
  change rounding (Acrobot seed 2), so "auto" enables it only off that list,
  and only on CPU (on GPU each cond costs a host sync per env step).
  eval_seeds: None = run_bench's legacy fixed eval key (999) for every seed;
  else one int per seed (run_bench(eval_seed=...), e.g. protocol A's fresh keys).
  Returns a list of dicts with the same keys as run_bench (wall_time_s /
  throughput are the shared program's wall time, amortised over seeds).
  """
  if reset_cond == "auto":
    # The gated reset saves work on CPU.  On an accelerator every lax.cond is a
    # device->host predicate copy plus a host sync, i.e. one per env step of every
    # train/eval rollout, which outweighs the skipped reset math: use the plain
    # (always-reset) step there.  Bitwise either way on the discrete envs.
    reset_cond = env_name not in CONTINUOUS_DYNAMICS and jax.default_backend() == "cpu"
  art = pickle.load(open(artifact, "rb")) if isinstance(artifact, str) else artifact
  rule_episodic.apply_artifact_arch(art)
  rp = art["rule"]; memconfig = art["memconfig"]
  hidden = 64
  rule_dyn, static_rule = split_rule(rp)
  prog, tenv, _ = _program(env_name, batch, horizon, inner_steps, eval_stride, hidden, static_rule, reset_cond,
                           (key_src, key_center), exact_rule=rule_dyn if exact else None)
  per = [_seed_inputs(tenv, s, inner_steps, batch, horizon, hidden, memconfig, key_src, key_center) for s in seeds]
  stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *per)
  if eval_seeds is None:
    eval_seeds = [999] * len(seeds)
  if len(eval_seeds) != len(seeds):
    raise ValueError("eval_seeds needs one entry per seed")
  args = (rule_dyn, tenv["tables"]) + tuple(stacked) + (jnp.asarray(eval_seeds, jnp.int32),)

  t0 = time.time()
  sig_key = (id(prog), str(jax.tree.structure(args)),
             tuple((jnp.shape(x), str(jnp.result_type(x))) for x in jax.tree.leaves(args)))
  if sig_key not in _COMPILED:
    _COMPILED[sig_key] = prog.lower(*args).compile()
    _STATS["compiles"] += 1; _STATS["compile_s"] += time.time() - t0
  tcomp = time.time() - t0
  vals = np.asarray(jax.block_until_ready(_COMPILED[sig_key](*args)))  # [S, V]
  total = time.time() - t0
  if timings is not None:
    timings.append({"env": env_name, "seeds": list(seeds), "compile_s": tcomp, "exec_s": total - tcomp})

  vidx = meta_train.validation_indices(inner_steps, eval_stride)
  outs = []
  total_interactions = inner_steps * horizon * batch
  for si, seed in enumerate(seeds):
    v = vals[si]
    curve = [(int((i + 1) * horizon * batch), float(x), None) for i, x in zip(vidx, v) if np.isfinite(x)]
    outs.append({
        "env": env_name, "seed": seed,
        "curve_interactions_greedyreturn": curve,
        "total_interactions": int(total_interactions),
        "wall_time_s": total / len(seeds),
        "throughput_trans_s": total_interactions * len(seeds) / total,
        "final_greedy": float(v[np.isfinite(v)][-1]) if np.isfinite(v).any() else None,
    })
  return outs


def run_suite(envs, artifact, seeds=(0, 1, 2), workers=2, on_result=None, **kw):
  """run_bench_seeds over many envs, `workers` envs in flight at once (threads).

  XLA:CPU leaves cores idle on these small sequential programs and JAX releases
  the GIL while compiling/executing, so overlapping envs (one compiling while
  another executes) cuts wall time without touching any program: results are
  identical to running the envs one by one.  Returns {env: list | Exception}.
  """
  from concurrent.futures import ThreadPoolExecutor
  art = pickle.load(open(artifact, "rb")) if isinstance(artifact, str) else artifact
  rule_episodic.apply_artifact_arch(art)  # module state set once, before any thread traces

  def one(env):
    try:
      res = run_bench_seeds(env, artifact=art, seeds=tuple(seeds), **kw)
    except Exception as ex:  # keep the suite going; caller decides
      res = ex
    if on_result is not None:
      on_result(env, res)
    return env, res

  if workers <= 1:
    return dict(one(e) for e in envs)
  with ThreadPoolExecutor(max_workers=workers) as pool:
    return dict(pool.map(one, envs))
