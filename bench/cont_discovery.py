"""Continuous-action discovery wave 1: head-space CMA on Brax env mixtures.

Fitness: inner-training validation improvement (late-minus-early mean reward/step)
averaged across continuous envs x 2 seeds, vectorized over the population with
nested vmap.  Seeded from the trained discrete rule (v11exp): the permutation-
equivariant rule architecture means probes are structurally identical to
discrete actions, so the meta-learned target-formation priors are a warm start
even though zero-shot transfer was negative — discovery re-grounds them.

Checkpoints to artifacts/contwave1_ckpt.pkl after every generation.
"""

from __future__ import annotations

import os
import sys
import time
import pickle

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import contenvs, agent_cont, rule_cont, cont_train
from nanodisco.core import Adam
from nanodisco.compilecache import enable as enable_compile_cache

HEAD_KEYS = ("pi_out", "pi_gain", "lr_scale", "pi_mem", "assoc_temp", "assoc_decay", "write_gate", "kernel_tau")

# v11exp-matched config
HIDDEN = 96
LATENT = 8
KEY_DIM = 32
VALUE_DIM = 64
SLOTS = 128
MEMVEC = 12
NUM_PROBES = 16
HORIZON = 20


# Opt-in: NANODISCO_WIDE=1 evaluates all fitness seeds in one vmapped call (CB3).
WIDE = os.environ.get("NANODISCO_WIDE", "0") == "1"


def make_env_fitness(env_name, batch, inner_steps, act_dim_cache={}):
  env = contenvs.make_env(env_name, batch, horizon=HORIZON)
  act_dim = env["act_dim"]
  obs_dim = env["obs_dim"]

  def eval_rule(rparams, rng):
    """Inner-train a fresh agent on this env; return validation improvement curve stats."""
    rng, k1, kr = jax.random.split(rng, 3)
    aparams = agent_cont.init_params(k1, obs_dim, act_dim, num_probes=NUM_PROBES,
                                     hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
    memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
    opt = Adam.init(aparams)
    env_state, obs = env["reset"](kr)
    astate = agent_cont.initial_state(batch, HIDDEN)

    def validation_fn(p):
      def vstep(carry, step_rng):
        es, o, hh = carry
        out_t, new_h = agent_cont.forward(p, hh, o, act_dim)
        act_rng, env_rng = jax.random.split(step_rng)
        action = agent_cont.sample_action(p, out_t, act_rng)
        nes, nobs, rew, term = env["step"](env_rng, es, action)
        new_h = jnp.where(term[:, None], jnp.zeros_like(new_h), new_h)
        return (nes, nobs, new_h), rew
      vr = jax.random.split(jax.random.PRNGKey(123), HORIZON)
      _, rews = jax.lax.scan(vstep, (env_state, obs, astate), vr)
      return jnp.mean(rews)

    rngs = jax.random.split(rng, inner_steps)
    rngs = jax.vmap(lambda r: jax.random.split(r, HORIZON))(rngs)
    carry, (vals, losses) = cont_train.scan_online_inner_updates_cont(
        aparams, opt, rparams, memory, env["step"], env_state, obs, astate, rngs,
        act_dim, HIDDEN, 3e-3, validation_fn, epochs=2, validation_stride=8)
    v = jnp.nan_to_num(vals, nan=-1.0)
    n = v.shape[0]
    early = v[0]
    late = jnp.mean(v[n // 2:])
    return late - 0.5 * early  # improvement-weighted, absolute-performance aware

  return eval_rule


def main():
  enable_compile_cache()
  env_names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["halfcheetah", "hopper", "walker2d"]
  pop = int(sys.argv[2]) if len(sys.argv) > 2 else 10
  gens = int(sys.argv[3]) if len(sys.argv) > 3 else 40
  inner_steps = int(sys.argv[4]) if len(sys.argv) > 4 else 48
  batch = int(sys.argv[5]) if len(sys.argv) > 5 else 64
  nseeds = int(sys.argv[6]) if len(sys.argv) > 6 else 2
  sigma0 = 0.2
  out_path = "artifacts/contwave1_ckpt.pkl"

  art = pickle.load(open("artifacts/nanodisco_rule_v11exp.pkl", "rb"))
  base_rule = dict(art.get("rule", art))
  base_rule["kernel_tau"] = jnp.asarray(0.0, dtype=jnp.float32)

  heads = {k: base_rule[k] for k in HEAD_KEYS if k in base_rule}
  z0, unravel = ravel_pytree(heads)
  ndim = z0.shape[0]
  print(f"discovery dim {ndim}, envs {env_names}, pop {pop}, gens {gens}, inner {inner_steps}, batch {batch}")

  def reconstruct(z):
    h = unravel(z)
    r = dict(base_rule)
    for k in h:
      r[k] = h[k]
    return r

  # per-env vectorized fitness: vmap over pop members
  env_fns = []
  for name in env_names:
    ef = make_env_fitness(name, batch, inner_steps)

    def make_vf(ef):
      vf = jax.jit(jax.vmap(lambda z, r: ef(reconstruct(z), r), in_axes=(0, 0)))
      return vf
    env_fns.append((name, make_vf(ef)))

  def fitness_pop(zs, gen):
    """zs: (pop, ndim). returns (pop,) mean fitness across envs x seeds."""
    if WIDE:
      # CB3: all (seed, member) evaluations as ONE vmapped call per env:
      # nseeds*pop*batch physics lanes per step instead of pop*batch, same
      # keys / same per-member math (rounding-level differences from batching).
      rngs = jnp.concatenate([jax.random.split(jax.random.PRNGKey(gen * 131 + seed * 7 + 1), pop)
                              for seed in range(nseeds)])
      zs_w = jnp.tile(zs, (nseeds, 1))
      totals = jnp.zeros((pop,), dtype=jnp.float32)
      for name, vf in env_fns:
        totals = totals + vf(zs_w, rngs).reshape(nseeds, pop).sum(0)
      return totals / (nseeds * len(env_fns))
    totals = jnp.zeros((pop,), dtype=jnp.float32)
    for seed in range(nseeds):
      rngs = jax.random.split(jax.random.PRNGKey(gen * 131 + seed * 7 + 1), pop)
      for name, vf in env_fns:
        fits = vf(zs, rngs)
        totals = totals + fits
    return totals / (nseeds * len(env_fns))

  # sep-CMA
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
    new_mean = np.sum(zs_np[elite] * weights[:, None], axis=0)
    mean = new_mean
    sigma = sigma * np.exp(0.02 * (fits[order[0]] - np.median(fits)))
    sigma = float(np.clip(sigma, 0.02, 0.5))
    dt = time.time() - t0
    hist.append((gen, float(fits[order[0]]), float(np.mean(fits)), sigma))
    print(f"gen {gen}: best {fits[order[0]]:.4f} mean {np.mean(fits):.4f} sigma {sigma:.3f} ({dt:.0f}s)", flush=True)
    if fits[order[0]] > best_fit:
      best_fit = float(fits[order[0]])
      best_z = zs_np[order[0]].copy()
    ck = {"mean": mean, "best_z": best_z, "best_fit": best_fit, "hist": hist,
          "base_rule": base_rule, "head_keys": list(HEAD_KEYS)}
    pickle.dump(ck, open(out_path, "wb"))

  # package final: reconstruct best and center
  final = {"best": reconstruct(jnp.asarray(best_z, dtype=jnp.float32)),
           "center": reconstruct(jnp.asarray(mean, dtype=jnp.float32)),
           "best_fit": best_fit, "hist": hist}
  pickle.dump(final, open("artifacts/contwave1_final.pkl", "wb"))
  print("done. best_fit", best_fit)


if __name__ == "__main__":
  main()
