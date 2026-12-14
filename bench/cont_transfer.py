"""Zero-shot transfer test: trained discrete rule (v11exp) driving continuous control.

The rule architecture is permutation-equivariant over the action axis — probes are
structurally identical to discrete actions.  If the meta-learned priors transfer,
the continuous system should learn with zero continuous-specific discovery.
"""

from __future__ import annotations

import sys
import time
import pickle

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco import contenvs, agent_cont, rule_cont, cont_train
from nanodisco.core import Adam
from nanodisco.compilecache import enable as enable_compile_cache


def main():
  enable_compile_cache()
  env_name = sys.argv[1] if len(sys.argv) > 1 else "halfcheetah"
  art_path = sys.argv[2] if len(sys.argv) > 2 else "artifacts/nanodisco_rule_v11exp.pkl"
  n_updates = int(sys.argv[3]) if len(sys.argv) > 3 else 200
  batch = int(sys.argv[4]) if len(sys.argv) > 4 else 256
  horizon = 20
  hidden = 96
  latent = 8       # matches v11exp feature dim 24 = 8+2*8
  key_dim = 32     # state-key dim; concat exact+smooth = 64 = key_input_dim
  value_dim = 64
  slots = 1024
  num_probes = 32

  env = contenvs.make_env(env_name, batch, horizon=horizon)
  rng = jax.random.PRNGKey(0)
  rng, k1 = jax.random.split(rng)
  aparams = agent_cont.init_params(k1, env["obs_dim"], env["act_dim"],
                                   num_probes=num_probes, hidden=hidden, latent=latent,
                                   rank=8, key_dim=key_dim)

  art = pickle.load(open(art_path, "rb"))
  rparams = dict(art.get("rule", art))
  rparams["kernel_tau"] = jnp.asarray(0.0, dtype=jnp.float32)
  memory = rule_cont.initial_memory(12, batch, key_dim=64, value_dim=value_dim, slots=slots)
  opt = Adam.init(aparams)

  rng, kr = jax.random.split(rng)
  env_state, obs = env["reset"](kr)
  astate = agent_cont.initial_state(batch, hidden)

  def validation_fn(p):
    def vstep(carry, step_rng):
      es, o, hh = carry
      out_t, new_h = agent_cont.forward(p, hh, o, env["act_dim"])
      act_rng, env_rng = jax.random.split(step_rng)
      action = agent_cont.sample_action(p, out_t, act_rng)
      nes, nobs, rew, term = env["step"](env_rng, es, action)
      new_h = jnp.where(term[:, None], jnp.zeros_like(new_h), new_h)
      return (nes, nobs, new_h), rew
    vr = jax.random.split(jax.random.PRNGKey(123), horizon)
    _, rews = jax.lax.scan(vstep, (env_state, obs, astate), vr)
    return jnp.mean(rews)

  rngs = jax.random.split(jax.random.PRNGKey(7), n_updates)
  rngs = jax.vmap(lambda r: jax.random.split(r, horizon))(rngs)

  scan = jax.jit(lambda ap, op, rm: cont_train.scan_online_inner_updates_cont(
      ap, op, rparams, rm, env["step"], env_state, obs, astate, rngs,
      env["act_dim"], hidden, 3e-3, validation_fn, epochs=2,
      validation_stride=10))

  print(f"TRANSFER TEST env={env_name} rule={art_path} act_dim={env['act_dim']} batch={batch}")
  t0 = time.time()
  carry, (vals, losses) = scan(aparams, opt, memory)
  jax.block_until_ready(vals)
  print(f"compile+run: {time.time()-t0:.1f}s")
  t0 = time.time()
  carry, (vals, losses) = scan(aparams, opt, memory)
  jax.block_until_ready(vals)
  dt = time.time() - t0
  total = n_updates * horizon * batch
  print(f"warm: {dt:.1f}s, {total/dt:,.0f} trans/s")
  v = np.asarray(vals)
  vv = v[~np.isnan(v)]
  print("val reward/step curve:", np.array2string(vv, precision=3, max_line_width=140))
  print(f"first={vv[0]:.3f} last={vv[-1]:.3f} max={np.max(vv):.3f} mean-loss={float(np.nanmean(np.asarray(losses))):.4f}")


if __name__ == "__main__":
  main()
