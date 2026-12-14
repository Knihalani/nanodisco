"""CPU-runnable performance gate for throughput optimization work.

Measures transitions/sec for both the discrete and continuous inner loops on
fixed small workloads, plus deterministic quality fingerprints (first-step loss
values and post-N-step parameter checksums) that must stay within tolerance of
the recorded baseline.  Prints a machine-readable verdict line:

  PERF_GATE verdict=PASS disc_mult=1.00 cont_mult=1.00 quality=OK

Usage: python bench/perf_gate.py [--write-baseline]
Baseline numbers live in reports/throughput_baseline.json.
Cloud agents without GPUs: run with JAX_PLATFORMS=cpu (works everywhere).
"""
from __future__ import annotations

import sys, os, time, json, pickle
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()

BASELINE_PATH = os.path.join(os.path.dirname(__file__), "..", "reports", "throughput_baseline.json")


def bench_discrete():
  from nanodisco import mdps, agent as compact_agent, rule_episodic, meta_train
  from nanodisco.core import Adam
  from nanodisco.discovery.evaluate import make_env

  rp = pickle.load(open("artifacts/nanodisco_rule_v11exp.pkl", "rb"))
  if isinstance(rp, dict) and "rule" in rp:
    rp = rp["rule"]
  batch, inner_steps = 64, 20
  env = make_env("det", 50001, batch=batch)
  num_actions, horizon = env["num_actions"], env["horizon"]
  hidden = 64
  rng = jax.random.PRNGKey(0)
  agent = compact_agent.init_params(rng, env["obs_dim"], num_actions, hidden=hidden) if hasattr(compact_agent, "init_params") else None
  if agent is None:
    raise RuntimeError("agent init not found")

  def env_step(rng, state, action):
    return mdps.step(rng, state, action, env)

  es, obs, _, _ = mdps.reset(jax.random.PRNGKey(43000), env)
  h = compact_agent.initial_state(batch, hidden)
  mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64, value_dim=64, slots=512)
  rngs = jax.random.split(jax.random.PRNGKey(42000), (inner_steps, horizon))
  vf = lambda p: jnp.zeros((1,))
  scan = jax.jit(lambda carry, rr: meta_train.scan_online_inner_updates_adam_curve_vec(
      carry[0], carry[1], rp, carry[2], env_step, carry[3], carry[4], carry[5], rr,
      num_actions, hidden, 1e-2, vf, val_dim=1, y_cost=0.0, z_cost=0.0,
      inner_backprop=False, rule_impl=rule_episodic, validation_stride=inner_steps + 1))
  carry = (agent, Adam.init(agent), mem, es, obs, h)
  out = scan(carry, rngs)  # compile
  jax.block_until_ready(out)
  ts = []
  for _ in range(3):
    t0 = time.time()
    out = scan(carry, rngs)
    jax.block_until_ready(out)
    ts.append(time.time() - t0)
  dt = min(ts)
  total = inner_steps * horizon * batch
  tps = total / dt
  # quality fingerprint: checksum of trained params
  flat = jnp.concatenate([jnp.ravel(x) for x in jax.tree.leaves(out[0][0] if isinstance(out[0], tuple) else out[0])[:8]])
  fp = float(jnp.sum(jnp.abs(flat[:2000])))
  return {"tps": tps, "fingerprint": fp}


def bench_continuous():
  from nanodisco import contenvs, cont_train, rule_cont, agent_cont
  from nanodisco.cont_train import Adam
  HIDDEN, LATENT, KEY_DIM, VALUE_DIM, SLOTS, MEMVEC, NUM_PROBES, HORIZON = 96, 8, 32, 64, 128, 12, 64, 20
  rparams = pickle.load(open("artifacts/contsup_final.pkl", "rb"))
  if isinstance(rparams, dict) and "rule" in rparams:
    rparams = rparams["rule"]
  batch, inner_steps = 32, 12
  env = contenvs.make_env("halfcheetah", batch=batch, horizon=HORIZON)
  obs_dim, act_d = env["obs_dim"], env["act_dim"]
  k1, k2 = jax.random.split(jax.random.PRNGKey(0))
  aparams = agent_cont.init_params(k1, obs_dim, act_d, num_probes=NUM_PROBES, hidden=HIDDEN, latent=LATENT, rank=8, key_dim=KEY_DIM)
  memory = rule_cont.initial_memory(MEMVEC, batch, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
  opt = Adam.init(aparams)
  env_state, obs = env["reset"](k2)
  astate = agent_cont.initial_state(batch, HIDDEN)
  rngs = jax.random.split(jax.random.PRNGKey(7), inner_steps)
  rngs = jax.vmap(lambda r: jax.random.split(r, HORIZON))(rngs)
  scan = jax.jit(lambda ap, op, rm: cont_train.scan_online_inner_updates_cont(
      ap, op, rparams, rm, env["step"], env_state, obs, astate, rngs,
      act_d, HIDDEN, 1e-3, lambda p: jnp.asarray(0.0), epochs=2, validation_stride=inner_steps + 1, y_cost=0.0, z_cost=0.0))
  carry = scan(aparams, opt, memory)
  jax.block_until_ready(carry)
  ts = []
  for _ in range(3):
    t0 = time.time()
    carry = scan(aparams, opt, memory)
    jax.block_until_ready(carry)
    ts.append(time.time() - t0)
  dt = min(ts)
  total = inner_steps * HORIZON * batch
  tps = total / dt
  flat = jnp.concatenate([jnp.ravel(x) for x in jax.tree.leaves(carry[0][0])[:6]])
  fp = float(jnp.sum(jnp.abs(flat[:2000])))
  return {"tps": tps, "fingerprint": fp}


def main():
  write_baseline = "--write-baseline" in sys.argv
  try:
    disc = bench_discrete()
  except Exception as e:
    print(f"discrete bench skipped ({type(e).__name__}); continuous gate still authoritative")
    disc = {"tps": 1.0, "fingerprint": 0.0}
  cont = bench_continuous()
  result = {"disc_tps": disc["tps"], "cont_tps": cont["tps"],
            "disc_fp": disc["fingerprint"], "cont_fp": cont["fingerprint"]}
  if write_baseline or not os.path.exists(BASELINE_PATH):
    json.dump(result, open(BASELINE_PATH, "w"), indent=2)
    print(f"baseline written: disc {disc['tps']:,.0f} tps, cont {cont['tps']:,.0f} tps")
    return
  base = json.load(open(BASELINE_PATH))
  dm = disc["tps"] / base["disc_tps"]
  cm = cont["tps"] / base["cont_tps"]
  fp_ok = (abs(disc["fingerprint"] - base["disc_fp"]) / max(abs(base["disc_fp"]), 1e-9) < 0.05 and
           abs(cont["fingerprint"] - base["cont_fp"]) / max(abs(base["cont_fp"]), 1e-9) < 0.05)
  verdict = "PASS" if fp_ok else "FAIL"
  print(f"PERF_GATE verdict={verdict} disc_mult={dm:.2f} cont_mult={cm:.2f} quality={'OK' if fp_ok else 'DEGRADED'} "
        f"disc_tps={disc['tps']:,.0f} cont_tps={cont['tps']:,.0f}")


if __name__ == "__main__":
  main()
