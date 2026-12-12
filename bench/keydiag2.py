import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, agent as compact_agent, meta_train, pixelenvs
from nanodisco.core import Adam

d = pickle.load(open("artifacts/nanodisco_rule_v3_adv.pkl", "rb"))
rp = d["rule"]; memconfig = d["memconfig"]

def deploy(env_name, seed, key_src, inner_steps=200):
  env = pixelenvs.make_env(env_name, 32, 20)
  obs_dim, A, hidden, batch, horizon = env["obs_dim"], env["num_actions"], 64, 32, 20
  agent = compact_agent.init_params(jax.random.PRNGKey(500 + seed), obs_dim, A, hidden=hidden,
                                    latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3, key_src=key_src)
  mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                     value_dim=memconfig["value_dim"], slots=memconfig["slots"])
  carry, obs = env["reset"](jax.random.PRNGKey(1000 + seed))
  h = compact_agent.initial_state(batch, hidden)
  rngs = jax.random.split(jax.random.PRNGKey(42 + seed), (inner_steps, horizon))
  finals, vals = meta_train.scan_online_inner_updates_adam_curve(
      agent, Adam.init(agent), rp, mem, env["step"], carry, obs, h, rngs, A, hidden, 1e-2,
      lambda p: 0.0, y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_episodic,
      validation_stride=9999)
  return finals

def memstats(finals, label):
  memory = finals[-1]
  keys = np.array(memory["slot_key"])
  k = keys.reshape(-1, keys.shape[-1])
  kn = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-8)
  sim = kn @ kn.T
  n = sim.shape[0]
  offdiag = sim[np.triu_indices(n, 1)]
  print(label, f"key pairwise cos: mean {offdiag.mean():.4f}", flush=True)

for ks in ("obs", "torso"):
  f = deploy("Breakout-MinAtar", 0, ks)
  memstats(f, f"breakout seed0 {ks}")
