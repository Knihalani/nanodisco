"""Smoke test: zero-shot v2 deployment on MinAtar pixel envs."""
import sys, pickle, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, agent as compact_agent, meta_train, pixelenvs
from nanodisco.core import Adam

art = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
rp = art["rule"]
memconfig = art["memconfig"]

BATCH = 32
HORIZON = 20
INNER = 100

for name in ("Breakout-MinAtar", "Freeway-MinAtar"):
    env = pixelenvs.make_env(name, BATCH, HORIZON)
    obs_dim, A = env["obs_dim"], env["num_actions"]
    agent = compact_agent.init_params(jax.random.PRNGKey(500), obs_dim, A, hidden=64, latent=8, rank=8,
                                      torso=(48,), key_dim=32, key_mode=3)
    mem = rule_episodic.initial_memory(memory=12, batch_size=BATCH, key_dim=64,
                                       value_dim=memconfig["value_dim"], slots=memconfig["slots"])
    hidden = 64
    def env_step(rng, state, action):
        return env["step"](rng, state, action)
    eval_env = pixelenvs.make_env(name, 32, HORIZON)
    validation_fn = pixelenvs.make_greedy_eval(eval_env, hidden, A)
    carry, obs = env["reset"](jax.random.PRNGKey(7))
    h = compact_agent.initial_state(BATCH, hidden)
    rngs = jax.random.split(jax.random.PRNGKey(42), (INNER, HORIZON))
    t0 = time.time()
    finals, vals = meta_train.scan_online_inner_updates_adam_curve(
        agent, Adam.init(agent), rp, mem, env_step, carry, obs, h, rngs, A, hidden, 1e-2,
        validation_fn, y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_episodic,
        validation_stride=10)
    dt = time.time() - t0
    v = np.array(vals)
    print(f"{name}: episode-return curve start {v[1]:.4f} mid {v[len(v)//2]:.4f} final {v[-1]:.4f} | {dt:.0f}s ({INNER*HORIZON*BATCH/dt/1000:.0f}k trans/s)", flush=True)
