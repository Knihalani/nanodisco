"""Key-concentration diagnostic on real pixel envs: pairwise cosine of memory keys
after deployment, v3 (no EMA) vs keyema artifact (EMA), plus keyema with EMA disabled."""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, meta_train, agent as compact_agent, pixelenvs
from nanodisco.core import Adam

def measure(artifact, key_ema, env_name="Freeway-MinAtar", steps=60):
  rule_episodic.KEY_EMA = key_ema
  rule_episodic.ITER_READS = 1
  d = pickle.load(open(artifact, "rb"))
  rp = d["rule"]; mc = d["memconfig"]
  batch, horizon = 32, 20
  env = pixelenvs.make_env(env_name, batch, horizon)
  agent = compact_agent.init_params(jax.random.PRNGKey(500), env["obs_dim"], env["num_actions"],
                                    hidden=64, latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)
  mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                     value_dim=mc["value_dim"], slots=mc["slots"])
  carry, obs = env["reset"](jax.random.PRNGKey(1000))
  h = compact_agent.initial_state(batch, 64)
  rngs = jax.random.split(jax.random.PRNGKey(42), (steps, horizon))
  finals, vals = meta_train.scan_online_inner_updates_adam_curve(
      agent, Adam.init(agent), rp, mem, env["step"], carry, obs, h, rngs, env["num_actions"], 64, 1e-2,
      lambda p: 0.0, y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_episodic,
      validation_stride=10000)
  memory = finals[-1]
  keys = np.array(memory["slot_key"])
  k = keys.reshape(-1, keys.shape[-1])
  norms = np.linalg.norm(k, axis=-1)
  live = norms > 1e-6
  k = k[live]
  kn = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-8)
  sim = kn @ kn.T
  off = sim[np.triu_indices(sim.shape[0], 1)]
  print(f"{artifact.split('/')[-1]} EMA={key_ema} {env_name}: live {live.mean():.2f} cos mean {off.mean():.4f} max {off.max():.4f}", flush=True)

measure("artifacts/nanodisco_rule_v3_adv.pkl", False)
measure("artifacts/nanodisco_rule_v4_keyema20.pkl", True)
measure("artifacts/nanodisco_rule_v4_keyema20.pkl", False)
print("DIAG DONE", flush=True)
