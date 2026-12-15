"""Deploy NanoDisco continuous on a brax env: long inner-training run IS the agent training.

Usage: python bench/cont_deploy.py ENV RULE_PKL OUT_PKL [inner_steps] [batch]
Saves trained agent params, reward curve, wall time, sample count.
"""
from __future__ import annotations

import sys, time, pickle
import os as _os

import jax
import jax.numpy as jnp

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
from nanodisco.compilecache import enable as enable_compile_cache
enable_compile_cache()
import nanodisco.backflip_env  # register demo env
from nanodisco import contenvs, cont_train, rule_cont, agent_cont
from nanodisco.cont_train import Adam

HIDDEN, LATENT, KEY_DIM, VALUE_DIM, SLOTS, MEMVEC, NUM_PROBES, HORIZON = 96, 8, 32, 64, 128, 12, 64, int(__import__("os").environ.get("DHORIZON", "20"))


def main():
  env_name = sys.argv[1] if len(sys.argv) > 1 else "backflip"
  rule_path = sys.argv[2]
  out_path = sys.argv[3]
  inner_steps = int(sys.argv[4]) if len(sys.argv) > 4 else 512
  batch = int(sys.argv[5]) if len(sys.argv) > 5 else 32

  env = contenvs.make_env(env_name, batch=batch, horizon=HORIZON)
  obs_dim, act_d = env["obs_dim"], env["act_dim"]
  rparams = pickle.load(open(rule_path, "rb"))
  if isinstance(rparams, dict) and "rule" in rparams:
    rparams = rparams["rule"]

  k1, k2 = jax.random.split(jax.random.PRNGKey(0))
  aparams = agent_cont.init_params(k1, obs_dim, act_d, num_probes=NUM_PROBES, hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
  _warm = _os.environ.get('DWARM', '')
  if _warm:
    _wa = pickle.load(open(_warm, 'rb'))
    aparams = jax.tree.map(jnp.asarray, _wa['agent'])
    print(f'warm-starting agent from {_warm}', flush=True)
  memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
  opt = Adam.init(aparams)
  (env_state, obs) = env["reset"](k2)
  astate = agent_cont.initial_state(batch, HIDDEN)

  nstages = int(_os.environ.get("DSTAGES", "1"))
  t0 = time.time()
  carry = (aparams, opt, env_state, obs, astate, memory)
  if nstages <= 1:
    rngs = jax.random.split(jax.random.PRNGKey(7), inner_steps)
    rngs = jax.vmap(lambda r: jax.random.split(r, HORIZON))(rngs)
    scan = jax.jit(lambda ap, op, rm: cont_train.scan_online_inner_updates_cont(
        ap, op, rparams, rm, env["step"], env_state, obs, astate, rngs,
        act_d, HIDDEN, float(_os.environ.get('DINNER_LR', '1e-3')), lambda p: jnp.asarray(0.0), epochs=int(_os.environ.get('DEPOCHS', '2')), validation_stride=inner_steps + 1, y_cost=0.0, z_cost=0.0))
    carry_out, _l = scan(aparams, opt, memory)
    jax.block_until_ready(carry_out)
    carry = tuple(carry_out) if len(carry_out) == 6 else tuple(carry_out[0])
  else:
    # annealing curriculum: stage i uses ASSIST_MAX schedule hi->lo
    import importlib
    _finshare = float(_os.environ.get("DFINAL_SHARE", "0"))
    if _finshare > 0.0 and nstages > 1:
      _per_final = int(inner_steps * _finshare)
      _per_rest = max(1, (inner_steps - _per_final) // (nstages - 1))
    else:
      _per_final = inner_steps // nstages
      _per_rest = _per_final
    for st in range(nstages):
      per = _per_final if st == nstages - 1 else _per_rest
      frac = st / max(nstages - 1, 1)
      if _os.environ.get("DNOASSIST"):
        amax = 0.0
      elif st == nstages - 1:
        amax = 0.0  # final stage fully unassisted: strict performance is trained, not just evaluated
      else:
        amax = 5.0 * (1.0 - frac) + 0.5 * frac
      _os.environ["ASSIST_MAX"] = str(amax)
      _os.environ["ASSIST_UPMAX"] = str(0.0 if (_os.environ.get("DNOASSIST") or st == nstages - 1) else 2.0 * (1.0 - frac) + 0.3 * frac)
      _fade0 = float(_os.environ.get("DFADE_START", "0.0"))
      if _fade0 > 0.0:
        _os.environ["LAUNCH_FADE"] = str(_fade0 * (1.0 - frac) if st < nstages - 1 else 0.0)
      _imit0 = float(_os.environ.get("DIMIT_START", "0.0"))
      if _imit0 > 0.0:
        _os.environ["IMIT_WEIGHT"] = str(_imit0 * (1.0 - frac) if st < nstages - 1 else 0.0)
      _gs = float(_os.environ.get("DGRAV_START", "0.55"))
      _os.environ["GRAVITY_SCALE"] = str(_gs + (1.0 - _gs) * frac)
      print(f"stage {st}: assist max {amax:.2f}", flush=True)
      env = contenvs.make_env(env_name, batch=batch, horizon=HORIZON)
      aparams_c, opt_c, env_state, obs, astate, memory = carry
      rngs = jax.random.split(jax.random.PRNGKey(100 + st), per)
      rngs = jax.vmap(lambda r: jax.random.split(r, HORIZON))(rngs)
      scan = jax.jit(lambda ap, op, rm: cont_train.scan_online_inner_updates_cont(
          ap, op, rparams, rm, env["step"], env_state, obs, astate, rngs,
          act_d, HIDDEN, float(_os.environ.get('DINNER_LR', '1e-3')), lambda p: jnp.asarray(0.0), epochs=int(_os.environ.get('DEPOCHS', '2')), validation_stride=per + 1, y_cost=0.0, z_cost=0.0))
      co, _l = scan(aparams_c, opt_c, memory)
      jax.block_until_ready(co)
      try:
        import numpy as _np
        _ll = _np.asarray(_l[1]) if isinstance(_l, tuple) else _np.asarray(_l)
        print(f"stage {st} done: loss mean {_np.nanmean(_ll):.3f}", flush=True)
      except Exception:
        pass
      carry = tuple(co) if len(co) == 6 else tuple(co[0])
      try:
        import pickle as _pkl
        _ck = dict(carry[0])
        _pkl.dump({"agent": {k: __import__("numpy").asarray(v) for k, v in _ck.items()} if isinstance(_ck, dict) else _ck,
                   "stage": st, "env": env_name}, open(out_path + f".stage{st}", "wb"))
        print(f"stage {st} checkpoint saved", flush=True)
      except Exception as _e:
        print(f"ckpt fail {_e}", flush=True)
  dt = time.time() - t0

  trained = carry[0]
  total_samples = inner_steps * HORIZON * batch
  pickle.dump({"agent": trained, "rule_path": rule_path, "env": env_name,
               "inner_steps": inner_steps, "batch": batch,
               "wall_time": dt, "samples": total_samples,
               "samples_per_sec": total_samples / dt}, open(out_path, "wb"))
  print(f"done: {inner_steps} inner steps, {total_samples:,} samples in {dt:.1f}s = {total_samples/dt:,.0f} samples/s")


if __name__ == "__main__":
  main()
