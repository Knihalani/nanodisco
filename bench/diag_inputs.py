"""Diagnostic: compare agent latent/input statistics across MDP vs pixel envs."""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, agent as compact_agent, pixelenvs, mdps
from nanodisco.discovery.evaluate import make_env

d = pickle.load(open("artifacts/nanodisco_rule_v3_adv.pkl", "rb"))
agent = d.get("agent") or d["agents"]["default"]

def agent_latents(agent, obs, num_actions):
  # replicate the torso forward pass to get latent features feeding the rule
  out, _ = compact_agent.forward(agent, compact_agent.initial_state(obs.shape[0], 64), obs, num_actions)
  return out

# pixel env obs
env = pixelenvs.make_env("Breakout-MinAtar", 32, 20)
carry, obs = env["reset"](jax.random.PRNGKey(0))
A = env["num_actions"]
pix_agent = compact_agent.init_params(jax.random.PRNGKey(500), env["obs_dim"], A, hidden=64,
                                      latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)
outp = agent_latents(pix_agent, obs, A)
print("pixel obs stats: mean", float(jnp.mean(obs)), "std", float(jnp.std(obs)), "max", float(jnp.max(np.abs(np.array(obs)))))
for k in ("latent", "features", "logits"):
  if k in outp:
    v = outp[k]
    print(f"pixel agent {k}: mean {float(jnp.mean(v)):.3f} std {float(jnp.std(v)):.3f} absmax {float(jnp.max(np.abs(np.array(v)))):.3f} shape {v.shape}")
print("pixel agent out keys:", sorted(outp.keys()))
