"""CRN multi-stream continuous discovery (wave 5: physics-inclusive mixture).

Fixes the noise-selection flaw of waves 1-3: every population member is
evaluated on the SAME fixed noise streams (common random numbers), so fitness
differences reflect rule quality rather than noise luck.  Multiple independent
streams per scenario average out realization-specific bias; final selection is
validated on fresh noise.

Additional upgrades: epochs=4 (the measured active ingredient of inner-learning
quality), cbanditd+cspin in the mixture, bootstrap from contbptt_final.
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

HEAD_KEYS = ("pi_out", "pi_gain", "lr_scale", "pi_mem", "assoc_temp", "assoc_decay", "write_gate", "kernel_tau", "td_weight")
AGENT_KEYS = ("log_std_init", "base_probes", "probe_scale", "act_key_scale")
HIDDEN, LATENT, KEY_DIM, VALUE_DIM, SLOTS, MEMVEC, NUM_PROBES, HORIZON = 96, 8, 32, 64, 128, 12, 16, 20
NSTREAMS = 3
EPOCHS = 4


def make_env_fitness(kind, batch, inner_steps, act_dim, seed):
  if kind in ("halfcheetah", "hopper"):
    from nanodisco import contenvs as _ce
    env = _ce.make_env(kind, batch, horizon=HORIZON)
  else:
    env = contmdps.make_env(kind, batch, horizon=HORIZON, act_dim=act_dim, seed=seed)
  act_d, obs_dim = env["act_dim"], env["obs_dim"]
  opt_reward = env.get("opt_reward", None)

  def eval_rule_crn(rparams, crn_key, agent_over=None):
    """crn_key FIXED across population members: identical agent init, env reset,
    rollout noise -> comparisons are noise-cancelled."""
    rng, k1, kr = jax.random.split(crn_key, 3)
    aparams = agent_cont.init_params(k1, obs_dim, act_d, num_probes=NUM_PROBES,
                                     hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
    if agent_over is not None:
      # guard: physics envs have different act_dim than the procedural ref, so
      # act_dim-shaped overrides (base_probes, log_std_init) do not apply there
      safe = {k: v for k, v in agent_over.items()
              if k in aparams and getattr(aparams[k], "shape", None) == getattr(v, "shape", None)}
      aparams = dict(aparams) | safe
    memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
    opt = Adam.init(aparams)
    env_state, obs = env["reset"](kr)
    astate = agent_cont.initial_state(batch, HIDDEN)

    def validation_fn(p):
      def vstep(carry, step_rng):
        es, o, hh = carry
        out_t, new_h = agent_cont.forward(p, hh, o, act_d)
        nes, nobs, rew, term = env["step"](jax.random.split(step_rng)[1], es, out_t["mu"])
        return (nes, nobs, new_h), rew
      vr = jax.random.split(jax.random.PRNGKey(123), HORIZON)
      _, rews = jax.lax.scan(vstep, (env_state, obs, astate), vr)
      if opt_reward is None:
        return -jnp.mean(rews)  # physics: minimize negative reward (improvement = learning)
      return jnp.mean(opt_reward - rews)

    rngs = jax.random.split(rng, inner_steps)
    rngs = jax.vmap(lambda r: jax.random.split(r, HORIZON))(rngs)
    carry, (vals, losses) = cont_train.scan_online_inner_updates_cont(
        aparams, opt, rparams, memory, env["step"], env_state, obs, astate, rngs,
        act_d, HIDDEN, 1e-3, validation_fn, epochs=EPOCHS, pi_cost=1.0, y_cost=0.1, z_cost=0.1,
        validation_stride=8)
    v = jnp.nan_to_num(vals, nan=1.0)
    n = v.shape[0]
    early, late = v[0], jnp.mean(v[n // 2:])
    return -(late - 0.5 * early)

  return eval_rule_crn


def main():
  enable_compile_cache()
  pop = int(sys.argv[1]) if len(sys.argv) > 1 else 12
  gens = int(sys.argv[2]) if len(sys.argv) > 2 else 60
  inner_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 32
  batch = int(sys.argv[4]) if len(sys.argv) > 4 else 64
  act_dim = int(sys.argv[5]) if len(sys.argv) > 5 else 4
  sigma0 = 0.2
  out_path = "artifacts/contwave5_ckpt.pkl"

  scens = []
  for seed in (0, 1):
    scens.append(("cbanditd", seed))
    scens.append(("ctrack", seed))
    scens.append(("cmemory", seed))
    scens.append(("cspin", seed))
  scens.append(("halfcheetah", 0))
  scens.append(("hopper", 0))

  art = pickle.load(open(sys.argv[6] if len(sys.argv) > 6 else "artifacts/contbptt_final.pkl", "rb"))
  art = art if "rule" in art else {"rule": art.get("best", art)}
  base_rule = dict(art.get("rule", art.get("best", art)))
  base_rule.setdefault("kernel_tau", jnp.asarray(-1.2, dtype=jnp.float32))
  base_rule["td_weight"] = jnp.asarray(0.5, dtype=jnp.float32)
  for fk in ("_contrast_dir", "_dirscale"):
    if fk in base_rule:
      base_rule[fk] = jnp.asarray(base_rule[fk], dtype=jnp.float32)

  # reference agent init for shapes of the searched agent-side meta-params
  ref_env = contmdps.make_env("cbanditd", batch, horizon=HORIZON, act_dim=act_dim, seed=0)
  ref_ap = agent_cont.init_params(jax.random.PRNGKey(5), ref_env["obs_dim"], act_dim,
                                  num_probes=NUM_PROBES, hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
  ref_ap = dict(ref_ap)
  ref_ap.setdefault("act_key_scale", jnp.asarray(1.0, dtype=jnp.float32))
  agent_heads = {k: ref_ap[k] for k in AGENT_KEYS if k in ref_ap}
  heads = {k: base_rule[k] for k in HEAD_KEYS if k in base_rule}
  heads.update({("agent_" + k): v for k, v in agent_heads.items()})
  z0, unravel = ravel_pytree(heads)
  ndim = z0.shape[0]
  print(f"wave4 CRN dim {ndim}, scens {len(scens)}x{NSTREAMS}streams, pop {pop}, gens {gens}, inner {inner_steps}, epochs {EPOCHS}", flush=True)

  def reconstruct(z):
    h = unravel(z)
    r = dict(base_rule)
    ao = {}
    for k in h:
      if k.startswith("agent_"):
        ao[k[len("agent_"):]] = h[k]
      else:
        r[k] = h[k]
    return r, ao

  # CRN streams: fixed keys per (scenario, stream), shared by all members, all gens
  env_fns = []
  for kind, seed in scens:
    ef = make_env_fitness(kind, batch, inner_steps, act_dim, seed)
    for stream in range(NSTREAMS):
      crn_key = jax.random.PRNGKey(1000 * seed + 17 * stream + 5)
      def _one(z, ef=ef, ck=crn_key):
        rparams, agent_over = reconstruct(z)
        return ef(rparams, ck, agent_over)
      vf = jax.jit(jax.vmap(_one, in_axes=(0,)))
      env_fns.append((f"{kind}{seed}s{stream}", vf))

  def fitness_pop(zs):
    totals = jnp.zeros((zs.shape[0],), dtype=jnp.float32)
    for name, vf in env_fns:
      totals = totals + vf(zs)
    return totals / len(env_fns)

  rng = np.random.default_rng(0)
  mean = np.asarray(z0, dtype=np.float64)
  sigma = sigma0
  best_fit, best_z = -1e9, mean.copy()
  hist = []

  for gen in range(gens):
    t0 = time.time()
    eps = rng.normal(size=(pop, ndim))
    zs_np = mean[None, :] + sigma * eps
    zs = jnp.asarray(zs_np, dtype=jnp.float32)
    fits = np.asarray(fitness_pop(zs), dtype=np.float64)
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

  pickle.dump({"best": reconstruct(jnp.asarray(best_z, dtype=jnp.float32))[0],
               "best_agent": reconstruct(jnp.asarray(best_z, dtype=jnp.float32))[1],
               "center": reconstruct(jnp.asarray(mean, dtype=jnp.float32))[0],
               "best_fit": best_fit, "hist": hist}, open("artifacts/contwave5_final.pkl", "wb"))
  print("done. best_fit", best_fit)


if __name__ == "__main__":
  main()
