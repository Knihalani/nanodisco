"""NanoDisco deployment benchmark on pixel envs — full metrics.

Logs per-update: interactions consumed, mean rollout reward rate, wall time.
Periodic greedy evaluation episodes. Same interaction budget protocol as the
Disco103 runner for head-to-head comparison.
"""
import sys, pickle, time, json
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, agent as compact_agent, meta_train, pixelenvs
from nanodisco.core import Adam


def run_bench(env_name, artifact="artifacts/nanodisco_rule_v2.pkl", inner_steps=400,
              batch=32, horizon=20, seed=0, eval_stride=25, key_src="obs", key_center=False,
              eval_seed=None):
  """eval_seed=None keeps the legacy fixed eval key (PRNGKey(999) for every seed);
  an int gives that eval stream instead (protocol A passes a fresh per-seed key)."""
  art = pickle.load(open(artifact, "rb"))
  rule_episodic.apply_artifact_arch(art)
  rp = art["rule"]; memconfig = art["memconfig"]
  env = pixelenvs.make_env(env_name, batch, horizon)
  obs_dim, A, hidden = env["obs_dim"], env["num_actions"], 64
  agent = compact_agent.init_params(jax.random.PRNGKey(500 + seed), obs_dim, A, hidden=hidden,
                                    latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3, key_src=key_src, key_center=key_center)
  mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                     value_dim=memconfig["value_dim"], slots=memconfig["slots"],
                                     **rule_episodic.ce_memconfig(agent, A))

  eval_env = pixelenvs.make_env(env_name, 32, horizon)
  ev = 999 if eval_seed is None else int(eval_seed)
  greedy_fn = pixelenvs.make_greedy_eval(eval_env, hidden, A, eval_seed=ev)
  stoch_fn = pixelenvs.make_probe_eval(eval_env, hidden, A, greedy=False, eval_seed=ev)

  # validation: greedy reward-rate primary; stochastic probe available post-hoc
  def validation_fn(p):
    return greedy_fn(p)

  env_step = env["step"]
  carry, obs = env["reset"](jax.random.PRNGKey(1000 + seed))
  h = compact_agent.initial_state(batch, hidden)
  rngs = jax.random.split(jax.random.PRNGKey(42 + seed), (inner_steps, horizon))

  t0 = time.time()
  finals, vals = meta_train.scan_online_inner_updates_adam_curve(
      agent, Adam.init(agent), rp, mem, env_step, carry, obs, h, rngs, A, hidden, 1e-2,
      validation_fn, y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_episodic,
      validation_stride=eval_stride)
  # dispatch is async: block before stopping the clock (wall/throughput were
  # previously measured on the enqueue only)
  finals, vals = jax.block_until_ready((finals, vals))
  total_time = time.time() - t0

  total_interactions = inner_steps * horizon * batch
  v = np.array(vals)
  curve = []
  for i, x in enumerate(v):
    if np.isfinite(x):
      curve.append((int((i + 1) * horizon * batch), float(x), None))
  return {
      "env": env_name,
      "curve_interactions_greedyreturn": curve,
      "total_interactions": int(total_interactions),
      "wall_time_s": total_time,
      "throughput_trans_s": total_interactions / total_time,
      "final_greedy": float(v[np.isfinite(v)][-1]) if np.isfinite(v).any() else None,
  }


if __name__ == "__main__":
  env_name = sys.argv[1] if len(sys.argv) > 1 else "Breakout-MinAtar"
  steps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
  out = run_bench(env_name, inner_steps=steps)
  print(json.dumps({k: out[k] for k in ("env", "total_interactions", "wall_time_s", "throughput_trans_s", "final_greedy")}, indent=1))
  print("curve", out["curve_interactions_greedyreturn"])
