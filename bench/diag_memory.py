"""Compare final memory state: learning vs collapsed pixel seeds, plus MDP reference."""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, agent as compact_agent, meta_train, pixelenvs
from nanodisco.core import Adam

d = pickle.load(open("artifacts/nanodisco_rule_v3_adv.pkl", "rb"))
rp = art_rule = d["rule"]; memconfig = d["memconfig"]

def deploy(env_name, seed, inner_steps=200):
  env = pixelenvs.make_env(env_name, 32, 20)
  obs_dim, A, hidden, batch, horizon = env["obs_dim"], env["num_actions"], 64, 32, 20
  agent = compact_agent.init_params(jax.random.PRNGKey(500 + seed), obs_dim, A, hidden=hidden,
                                    latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)
  mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                     value_dim=memconfig["value_dim"], slots=memconfig["slots"])
  env_step = env["step"]
  carry, obs = env["reset"](jax.random.PRNGKey(1000 + seed))
  h = compact_agent.initial_state(batch, hidden)
  rngs = jax.random.split(jax.random.PRNGKey(42 + seed), (inner_steps, horizon))
  vf = lambda p: 0.0
  finals, vals = meta_train.scan_online_inner_updates_adam_curve(
      agent, Adam.init(agent), rp, mem, env_step, carry, obs, h, rngs, A, hidden, 1e-2,
      vf, y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_episodic,
      validation_stride=inner_steps + 1)
  return finals

def memstats(finals, label):
  memory = finals[-1]
  keys = np.array(memory["slot_key"])  # (batch?, slots, keydim) or (slots, keydim)?
  mass = np.array(memory["slot_mass"])
  print(label, "memory keys:", sorted(memory.keys()))
  print(label, "slot_key shape", keys.shape, "mass shape", mass.shape)
  k = keys.reshape(-1, keys.shape[-1])
  kn = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-8)
  sim = kn @ kn.T
  n = sim.shape[0]
  offdiag = sim[np.triu_indices(n, 1)]
  print(label, f"key pairwise cos: mean {offdiag.mean():.4f} max {offdiag.max():.4f} min {offdiag.min():.4f}")
  print(label, f"mass: mean {mass.mean():.3f} frac>0.1 {(mass > 0.1).mean():.3f}")

for seed in (0, 7):
  f = deploy("Breakout-MinAtar", seed)
  memstats(f, f"breakout seed{seed}")
