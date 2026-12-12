"""MDP reference memory-key stats — is high key similarity normal?"""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, mdps, meta_train
from nanodisco.core import Adam
from nanodisco.discovery.evaluate import make_env

d = pickle.load(open("artifacts/nanodisco_rule_v3_adv.pkl", "rb"))
rp = d["rule"]
agent = d.get("agent") or d["agents"]["default"]
memconfig = {"value_dim": 64, "slots": 1024}

env = make_env("stoch", 50001)
batch, horizon = env["batch_size"], env["horizon"]
mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64, value_dim=64, slots=1024)
es, obs, _, _ = mdps.reset(jax.random.PRNGKey(1000), env)
HID = int(agent["gru_h"]["w"].shape[0])
from nanodisco import agent as compact_agent
h = compact_agent.initial_state(batch, HID)
rngs = jax.random.split(jax.random.PRNGKey(42), (150, horizon))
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
print(f"MDP stoch key pairwise cos: mean {offdiag.mean():.4f} max {offdiag.max():.4f}")
print("mass mean", float(np.array(memory['slot_mass']).mean()))
