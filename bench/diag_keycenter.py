"""Mechanism validation: memory-key pairwise cosine in highdim concentrated deployment,
with and without batch-centered key pathway."""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, mdps, meta_train, agent as compact_agent
from nanodisco.core import Adam
from nanodisco.envgroups import make_one_env

d = pickle.load(open("artifacts/nanodisco_rule_v3_adv.pkl", "rb"))
rp = d["rule"]

for kc in (0, 2):
  env = make_one_env("stoch", 61001, 24, 16, 4, 20, obs_dim=160, embed_mode="concentrated")
  batch, horizon = env["batch_size"], env["horizon"]
  agent = compact_agent.init_params(jax.random.PRNGKey(200), env["obs_dim"], env["num_actions"],
                                    hidden=64, latent=8, rank=8, torso=(48,), key_dim=32,
                                    key_mode=3, key_center=kc)
  mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64, value_dim=64, slots=1024)
  es, obs, _, _ = mdps.reset(jax.random.PRNGKey(1000), env)
  HID = 64
  h = compact_agent.initial_state(batch, HID)
  rngs = jax.random.split(jax.random.PRNGKey(42), (80, horizon))
  def env_step(rng, state, action):
    return mdps.step(rng, state, action, env)
  finals, vals = meta_train.scan_online_inner_updates_adam_curve(
      agent, Adam.init(agent), rp, mem, env_step, es, obs, h, rngs, env["num_actions"], HID, 1e-2,
      lambda p: 0.0, y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_episodic,
      validation_stride=200)
  memory = finals[-1]
  keys = np.array(memory["slot_key"])
  k = keys.reshape(-1, keys.shape[-1])
  kn = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-8)
  sim = kn @ kn.T
  n = sim.shape[0]
  offdiag = sim[np.triu_indices(n, 1)]
  print(f"hidim kc={kc}: key pairwise cos mean {offdiag.mean():.4f} max {offdiag.max():.4f}", flush=True)
