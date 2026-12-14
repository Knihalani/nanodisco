"""Continuous discovery wave 3: wave-2 seed + substrate random-subspace search.

Physics-free continuous tasks with known optimal reward (cbandit/ctrack/cmemory):
fitness is negative exact regret improvement, densely measurable with zero noise
floor issues.  Mirrors the procedural-MDP bootstrapping that made discrete
discovery work.  Checkpoints to artifacts/contwave2_ckpt.pkl.
"""

from __future__ import annotations

import sys
import time
import pickle

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import contmdps, agent_cont, rule_cont, cont_train
from nanodisco.core import Adam
from nanodisco.compilecache import enable as enable_compile_cache

HEAD_KEYS = ("pi_out", "pi_gain", "lr_scale", "pi_mem", "assoc_temp", "assoc_decay", "write_gate", "kernel_tau")

HIDDEN = 96
LATENT = 8
KEY_DIM = 32
VALUE_DIM = 64
SLOTS = 128
MEMVEC = 12
NUM_PROBES = 16
HORIZON = 20


def make_env_fitness(kind, batch, inner_steps, act_dim, seed):
  env = contmdps.make_env(kind, batch, horizon=HORIZON, act_dim=act_dim, seed=seed)
  act_d = env["act_dim"]
  obs_dim = env["obs_dim"]
  opt_reward = env["opt_reward"]

  def eval_rule(rparams, rng):
    rng, k1, kr = jax.random.split(rng, 3)
    aparams = agent_cont.init_params(k1, obs_dim, act_d, num_probes=NUM_PROBES,
                                     hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
    memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
    opt = Adam.init(aparams)
    env_state, obs = env["reset"](kr)
    astate = agent_cont.initial_state(batch, HIDDEN)

    def validation_fn(p):
      def vstep(carry, step_rng):
        es, o, hh = carry
        out_t, new_h = agent_cont.forward(p, hh, o, act_d)
        act_rng, env_rng = jax.random.split(step_rng)
        nes, nobs, rew, term = env["step"](env_rng, es, out_t["mu"])
        return (nes, nobs, new_h), rew
      vr = jax.random.split(jax.random.PRNGKey(123), HORIZON)
      _, rews = jax.lax.scan(vstep, (env_state, obs, astate), vr)
      # negative exact regret: opt - achieved (lower regret better -> negate for fitness)
      return jnp.mean(opt_reward - rews)

    rngs = jax.random.split(rng, inner_steps)
    rngs = jax.vmap(lambda r: jax.random.split(r, HORIZON))(rngs)
    carry, (vals, losses) = cont_train.scan_online_inner_updates_cont(
        aparams, opt, rparams, memory, env["step"], env_state, obs, astate, rngs,
        act_d, HIDDEN, 1e-3, validation_fn, epochs=2, pi_cost=1.0, y_cost=0.1, z_cost=0.1, validation_stride=8)
    v = jnp.nan_to_num(vals, nan=1.0)  # regret per eval point
    n = v.shape[0]
    early = v[0]
    late = jnp.mean(v[n // 2:])
    # fitness: negative regret, improvement-weighted (lower regret = better)
    return -(late - 0.5 * early)

  return eval_rule


def main():
  enable_compile_cache()
  pop = int(sys.argv[1]) if len(sys.argv) > 1 else 12
  gens = int(sys.argv[2]) if len(sys.argv) > 2 else 60
  inner_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 32
  batch = int(sys.argv[4]) if len(sys.argv) > 4 else 64
  act_dim = int(sys.argv[5]) if len(sys.argv) > 5 else 4
  sigma0 = 0.2
  out_path = "artifacts/contwave3c_ckpt.pkl"

  # scenario mixture: multiple seeds per family for generalization
  scens = []
  for seed in (0, 1):
    scens.append(("cbanditd", seed) if seed == 0 else ("cbandit", seed))
    scens.append(("ctrack", seed))
    scens.append(("cmemory", seed))

  art = pickle.load(open("artifacts/nanodisco_rule_v11exp.pkl", "rb"))
  base_rule = dict(art.get("rule", art))
  base_rule["kernel_tau"] = jnp.asarray(-1.2, dtype=jnp.float32)

  heads = {k: base_rule[k] for k in HEAD_KEYS if k in base_rule}
  # seed head positions from wave-2 best when present
  import os as _os
  z0_override = None
  if _os.path.exists("artifacts/contwave2_ckpt.pkl"):
    ck2 = pickle.load(open("artifacts/contwave2_ckpt.pkl", "rb"))
    z0_override = ck2["best_z"]
  if z0_override is not None:
    _z0tmp, _unftmp = ravel_pytree(heads)
    if len(z0_override) == len(np.asarray(_z0tmp)):
      heads = _unftmp(jnp.asarray(z0_override, dtype=jnp.float32))
      for k in heads:
        base_rule[k] = heads[k]

  # substrate random subspace (proven pattern from discrete constrained discovery):
  # z=0 reproduces the seed substrate; perturbations scale-calibrated per leaf.
  core_dim = int(sys.argv[6]) if len(sys.argv) > 6 else 64
  managed = set(HEAD_KEYS) | {"pi_in_scale", "key_in_scale", "qrefine"}
  core_keys = [k for k in base_rule if k not in managed and not str(k).startswith("_")]
  core_dict = {k: base_rule[k] for k in core_keys}
  core_flat0, core_unflat = ravel_pytree(core_dict)
  ncore = int(core_flat0.size)
  prngc = np.random.default_rng(4217)
  Pc = prngc.normal(0.0, 1.0, size=(ncore, core_dim)).astype(np.float32)
  Pc /= np.sqrt(core_dim)
  ofs = 0
  for leaf in jax.tree.leaves(core_dict):
    n = int(np.prod(leaf.shape))
    lstd = float(np.std(np.array(leaf))) + 1e-8
    Pc[ofs:ofs + n] *= (0.3 * lstd)
    ofs += n
  Pc = jnp.array(Pc)
  core_flat0j = jnp.array(core_flat0, dtype=jnp.float32)
  core_z0 = jnp.zeros((core_dim,), dtype=jnp.float32)

  heads["core_z"] = core_z0
  z0, unravel = ravel_pytree(heads)
  ndim = z0.shape[0]
  print(f"wave3 dim {ndim}, scens {len(scens)}, pop {pop}, gens {gens}, inner {inner_steps}", flush=True)

  def reconstruct(z):
    h = unravel(z)
    cz = h.pop("core_z")
    r = dict(base_rule)
    for k in h:
      r[k] = h[k]
    r = r | core_unflat(core_flat0j + Pc @ cz)
    return r

  env_fns = []
  for kind, seed in scens:
    ef = make_env_fitness(kind, batch, inner_steps, act_dim, seed)
    vf = jax.jit(jax.vmap(lambda z, r, ef=ef: ef(reconstruct(z), r), in_axes=(0, 0)))
    env_fns.append((f"{kind}{seed}", vf))

  def fitness_pop(zs, gen):
    # noise-immune selection: identical evaluation noise across population members
    # (common random numbers) so fitness differences reflect rule quality, not
    # noise luck -- the measured failure mode of per-member noise.  Multiple
    # noise seeds averaged to reduce the variance further.
    totals = jnp.zeros((pop,), dtype=jnp.float32)
    nseeds_fit = 3
    for s in range(nseeds_fit):
      shared = jax.random.split(jax.random.PRNGKey(gen * 131 + s * 17 + 1), 1)[0]
      rngs = jnp.repeat(shared[None], pop, axis=0) if shared.ndim == 0 else jnp.broadcast_to(shared[None], (pop,) + shared.shape)
      # split once per member-count but identical keys: vmap evaluates same noise
      rngs = jax.random.split(shared, pop) * 0 + shared  # (pop, 2) identical rows
      for name, vf in env_fns:
        fits = vf(zs, rngs)
        totals = totals + fits
    return totals / (len(env_fns) * nseeds_fit)

  rng = np.random.default_rng(0)
  mean = np.asarray(z0, dtype=np.float64)
  sigma = sigma0
  best_fit = -1e9
  best_z = mean.copy()
  hist = []

  for gen in range(gens):
    t0 = time.time()
    eps = rng.normal(size=(pop, ndim))
    zs_np = mean[None, :] + sigma * eps
    zs = jnp.asarray(zs_np, dtype=jnp.float32)
    fits = np.asarray(fitness_pop(zs, gen), dtype=np.float64)
    order = np.argsort(-fits)
    elite = order[: max(2, pop // 4)]
    weights = np.log(len(elite) + 0.5) - np.log(np.arange(1, len(elite) + 1))
    weights /= weights.sum()
    mean = np.sum(zs_np[elite] * weights[:, None], axis=0)
    sigma = float(np.clip(sigma * np.exp(0.02 * (fits[order[0]] - np.median(fits))), 0.02, 0.5))
    dt = time.time() - t0
    hist.append((gen, float(fits[order[0]]), float(np.mean(fits)), sigma))
    print(f"gen {gen}: best {fits[order[0]]:.4f} mean {np.mean(fits):.4f} sigma {sigma:.3f} ({dt:.0f}s)", flush=True)
    if fits[order[0]] > best_fit:
      best_fit = float(fits[order[0]])
      best_z = zs_np[order[0]].copy()
    pickle.dump({"mean": mean, "best_z": best_z, "best_fit": best_fit, "hist": hist,
                 "base_rule": base_rule, "head_keys": list(HEAD_KEYS)}, open(out_path, "wb"))

  pickle.dump({"best": reconstruct(jnp.asarray(best_z, dtype=jnp.float32)),
               "center": reconstruct(jnp.asarray(mean, dtype=jnp.float32)),
               "best_fit": best_fit, "hist": hist}, open("artifacts/contwave3c_final.pkl", "wb"))
  print("done. best_fit", best_fit)


if __name__ == "__main__":
  main()
