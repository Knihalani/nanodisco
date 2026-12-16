"""Evaluate leap nano artifact vs untrained control: batched deterministic rollouts, reward/step."""
import sys, pickle
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/mujoco_playground")
from mujoco_playground import manipulation
from nanodisco import agent_cont

def rollout(params, batch, steps, seed=0):
  import os
  env = manipulation.load(os.environ.get("EVAL_ENV", "LeapCubeRotateZAxis"), config_overrides={"impl": "jax"})
  act_dim = env.action_size
  sts = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(seed), batch))
  h0 = agent_cont.initial_state(batch, 96)
  def astep(carry, r):
    st, h, phase = carry
    obs = (st.obs["privileged_state"] if "privileged_state" in st.obs else st.obs["state"]) if isinstance(st.obs, dict) else st.obs
    obs = jnp.concatenate([obs.reshape((batch, -1)), jnp.full((batch, 1), phase, dtype=jnp.float32)], axis=-1).astype(jnp.float32)
    out, nh = agent_cont.forward(params, h, obs, act_dim)
    a = out["mu"]
    ns = jax.vmap(env.step)(st, a)
    done = ns.done.astype(jnp.float32) > 0.5
    fresh = jax.vmap(env.reset)(jax.random.split(r, batch))
    ns = jax.tree.map(lambda f, c: jnp.where(done.reshape((-1,) + (1,) * (f.ndim - 1)), f, c) if f.ndim > 0 and f.shape[0] == batch else c, fresh, ns)
    return (ns, nh, phase + 1.0 / 20), ns.reward
  _, rews = jax.jit(lambda c, rs: jax.lax.scan(astep, c, rs))((sts, h0, 0.0), jax.random.split(jax.random.PRNGKey(1), steps))
  return np.asarray(rews)

def main():
  batch, steps = 128, 300
  for label, path in [("trained", sys.argv[1]), ("control", None)]:
    if path:
      art = pickle.load(open(path, "rb"))
      params = art["agent"] if isinstance(art, dict) and "agent" in art else art
    else:
      import os
      env0 = manipulation.load(os.environ.get("EVAL_ENV", "LeapCubeRotateZAxis"), config_overrides={"impl": "jax"})
      o0 = env0.reset(jax.random.PRNGKey(0)).obs
      od = int(((o0["privileged_state"] if "privileged_state" in o0 else o0["state"]) if isinstance(o0, dict) else o0).shape[-1]) + 1
      params = agent_cont.init_params(jax.random.PRNGKey(0), od, env0.action_size, num_probes=16, hidden=96, latent=8, rank=8, key_dim=32)
    r = rollout(params, batch, steps)
    print(f"{label}: mean reward/step {r.mean():.4f} | first50 {r[:50].mean():.4f} last50 {r[-50:].mean():.4f}", flush=True)

if __name__ == "__main__":
  main()
