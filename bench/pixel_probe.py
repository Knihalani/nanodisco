"""Probe: does v2 learn at all on MinAtar? track rollout reward directly."""
import sys, pickle, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, agent as compact_agent, meta_train, pixelenvs
from nanodisco.core import Adam

art = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
rp = art["rule"]; memconfig = art["memconfig"]
BATCH, HORIZON, INNER = 32, 20, 60
name = "Breakout-MinAtar"
env = pixelenvs.make_env(name, BATCH, HORIZON)
obs_dim, A = env["obs_dim"], env["num_actions"]
print("obs_dim", obs_dim, "A", A)
agent = compact_agent.init_params(jax.random.PRNGKey(500), obs_dim, A, hidden=64, latent=8, rank=8,
                                  torso=(48,), key_dim=32, key_mode=3)
mem = rule_episodic.initial_memory(memory=12, batch_size=BATCH, key_dim=64,
                                   value_dim=memconfig["value_dim"], slots=memconfig["slots"])
hidden = 64

# manual loop: rollout -> update, print mean reward per rollout
import functools
env_step = env["step"]
carry, obs = env["reset"](jax.random.PRNGKey(7))
h = compact_agent.initial_state(BATCH, hidden)

def rollout_rew(p, h, carry, obs, rng):
    def step_fn(c, r_):
        carry_, obs_, h_, rews = c
        out, nh = compact_agent.forward(p, h_, obs_, A)
        act = jax.random.categorical(r_, out["logits"], axis=-1).astype(jnp.int32)
        nc, no, r, t = env_step(r_, carry_, act)
        nh = jnp.where(t[:, None], jnp.zeros_like(nh), nh)
        return (nc, no, nh, rews + r), None
    rngs = jax.random.split(rng, HORIZON)
    (c2, o2, h2, rews), _ = jax.lax.scan(step_fn, (carry, obs, h, jnp.zeros(BATCH)), rngs)
    return rews.mean()

# random baseline
rr = jax.jit(rollout_rew)(agent, h, carry, obs, jax.random.PRNGKey(1))
print("random-agent rollout reward/step:", float(rr))

# full inner training via scan harness
def validation_fn(p):
    return rollout_rew(p, h, carry, obs, jax.random.PRNGKey(1))
rngs = jax.random.split(jax.random.PRNGKey(42), (INNER, HORIZON))
t0 = time.time()
finals, vals = meta_train.scan_online_inner_updates_adam_curve(
    agent, Adam.init(agent), rp, mem, env_step, carry, obs, h, rngs, A, hidden, 1e-2,
    validation_fn, y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_episodic,
    validation_stride=10)
print("time", time.time()-t0)
print("rollout-reward curve (on fixed probe):", np.round(np.array(vals), 4))
