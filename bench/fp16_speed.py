"""Steady-state fp16 vs fp32 throughput, interleaved to cancel contention drift."""
import sys, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
import pickle
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco import agent as compact_agent, meta_train, pixelenvs
import nanodisco.core as nc

art = pickle.load(open("artifacts/nanodisco_rule_v4.pkl", "rb"))
rule = art["rule"]

def make(dtype):
    env = pixelenvs.make_env("Breakout-MinAtar", 64, 20)
    obs_dim, A, hidden = env["obs_dim"], env["num_actions"], 64
    agent = compact_agent.init_params(jax.random.PRNGKey(500), obs_dim, A, hidden=hidden,
                                      latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)
    mem = rule_episodic.initial_memory(memory=12, batch_size=64, key_dim=64,
                                       value_dim=64, slots=1024, storage_dtype=dtype)
    carry, obs = env["reset"](jax.random.PRNGKey(1000))
    h = compact_agent.initial_state(64, hidden)
    def run(nsteps, seed):
        rngs = jax.random.split(jax.random.PRNGKey(seed), (nsteps, 20))
        t0 = time.time()
        out = meta_train.scan_online_inner_updates_adam(
            agent, nc.Adam.init(agent), rule, mem, env["step"], carry, obs, h, rngs,
            A, hidden, 1e-2, inner_backprop=False, rule_impl=rule_episodic)
        jax.block_until_ready(out)
        return time.time() - t0
    return run

runs = {jnp.float32: make(jnp.float32), jnp.float16: make(jnp.float16)}
# warmup/compile both
for dtype in (jnp.float32, jnp.float16):
    runs[dtype](20, 0)
res = {jnp.float32: [], jnp.float16: []}
for rep in range(3):
    for dtype in (jnp.float32, jnp.float16):
        dt = runs[dtype](100, 100 + rep)
        res[dtype].append(100 * 20 * 64 / dt)
        print(("fp32" if dtype == jnp.float32 else "fp16"), f"rep{rep}: {100*20*64/dt/1000:.0f}k trans/s", flush=True)
import numpy as np
print("fp32 mean", round(np.mean(res[jnp.float32])/1000,1), "fp16 mean", round(np.mean(res[jnp.float16])/1000,1))
print("SPEEDUP", round(np.mean(res[jnp.float16])/np.mean(res[jnp.float32]), 2))
