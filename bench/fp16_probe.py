"""fp16 storage quality+speed probe on v4: one stoch cell + throughput, vs fp32."""
import sys, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
import numpy as np
import pickle
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1

art = pickle.load(open("artifacts/nanodisco_rule_v4.pkl", "rb"))
rule = art["rule"]

# quick throughput comparison: retrieval-dominated inner updates at batch 64
from nanodisco import agent as compact_agent, meta_train, pixelenvs
def bench_storage(dtype, slots=1024):
    env = pixelenvs.make_env("Breakout-MinAtar", 64, 20)
    obs_dim, A, hidden = env["obs_dim"], env["num_actions"], 64
    agent = compact_agent.init_params(jax.random.PRNGKey(500), obs_dim, A, hidden=hidden,
                                      latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)
    mem = rule_episodic.initial_memory(memory=12, batch_size=64, key_dim=64,
                                       value_dim=64, slots=slots, storage_dtype=dtype)
    carry, obs = env["reset"](jax.random.PRNGKey(1000))
    h = compact_agent.initial_state(64, hidden)
    rngs = jax.random.split(jax.random.PRNGKey(42), (30, 20))
    t0 = time.time()
    out = meta_train.scan_online_inner_updates_adam(
        agent, compact_agent.adam_init(agent) if hasattr(compact_agent, "adam_init") else __import__("nanodisco.core", fromlist=["Adam"]).Adam.init(agent),
        rule, mem, env["step"], carry, obs, h, rngs, A, hidden, 1e-2,
        inner_backprop=False, rule_impl=rule_episodic)
    jax.block_until_ready(out)
    dt = time.time() - t0
    return 30 * 20 * 64 / dt, dt

import nanodisco.core as nc
for dtype, name in ((jnp.float32, "fp32"), (jnp.float16, "fp16")):
    tput, dt = bench_storage(dtype)
    print(f"{name}: {tput/1000:.0f}k trans/s ({dt:.1f}s incl compile)", flush=True)
print("THROUGHPUT PROBE DONE")
