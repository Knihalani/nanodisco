"""Verify the contrast-gain patch is init-neutral: expanded params = identical output."""
import sys
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
import numpy as np
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1

rng = jax.random.PRNGKey(0)
fdim = rule_episodic.feature_dim(8)
rank = 16
p = rule_episodic.init_params(rng, fdim, latent=8, rank=rank, key_dim=16, value_dim=8, slots=32)
print("pi_gain w shape:", p["pi_gain"]["w"].shape)  # rank+1 = 17

# expand to rank+5 with zeros
def expand_gain(params, n_stats=4):
    w = params["pi_gain"]["w"]
    rankp1 = w.shape[0]
    neww = jnp.zeros((rankp1 + n_stats, 1), dtype=w.dtype)
    neww = neww.at[:rankp1].set(w)
    return params | {"pi_gain": {"w": neww, "b": params["pi_gain"]["b"]}}

pe = expand_gain(p)
print("expanded w shape:", pe["pi_gain"]["w"].shape)

# fake agent output + memory
T, B, A = 6, 4, 3
key = jax.random.PRNGKey(1)
agent_out = {
    "logits": jax.random.normal(key, (T, B, A)),
    "z": jax.random.normal(key, (T, B, A, 8)),
    "key": jax.random.normal(key, (T, B, A, 16)),
    "state_key": jax.random.normal(key, (T, B, 8)),
}
actions = jax.random.randint(key, (T, B), 0, A)
rewards = jax.random.normal(key, (T, B))
terminal = jnp.zeros((T, B), dtype=bool)
mem = rule_episodic.initial_memory(memory=8, batch_size=B, key_dim=16, value_dim=8, slots=32)

out1, m1 = rule_episodic.apply_rule(p, mem, agent_out, actions, rewards, terminal)
out2, m2 = rule_episodic.apply_rule(pe, mem, agent_out, actions, rewards, terminal)
d = float(jnp.max(jnp.abs(out1["pi"] - out2["pi"])))
print("max pi diff original vs expanded:", d)
assert d < 1e-5, "NOT init-neutral!"
print("INIT-NEUTRAL OK")
