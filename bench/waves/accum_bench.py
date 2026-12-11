import sys, time, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import numpy as np
import jax, jax.numpy as jnp
from nanodisco import rule_episodic

which = sys.argv[1] if len(sys.argv) > 1 else "off"
rule_episodic.ACCUM_WRITE = (which == "on")

import subprocess
# reuse throughput bench by exec'ing its core: simplest is to time eval_discovered steps
from regression_eval import load_artifact, initial_memory, make_env
from nanodisco import mdps
from nanodisco.discovery.evaluate import eval_discovered

rp, memconfig, agent = load_artifact("artifacts/nanodisco_rule_v2.pkl")
rp = dict(rp)
rp["accum_theta"] = jnp.array(1.5, dtype=jnp.float32)
rp["accum_rate"] = jnp.array(-4.0, dtype=jnp.float32)
env = make_env("stoch", 50001)
qtab, vtab = mdps.q_tables(env, gamma=0.99)
mem = initial_memory(memconfig, env["batch_size"])

t0 = time.time()
vals, _ = eval_discovered(rp, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic, inner_steps=150, seed=1)
vals[-1][2].block_until_ready() if hasattr(vals[-1][2], 'block_until_ready') else None
t1 = time.time()
# second run warm
t2 = time.time()
vals, _ = eval_discovered(rp, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic, inner_steps=150, seed=1)
t3 = time.time()
n_trans = 150 * env["horizon"] * env["batch_size"]
print(f"ACCUM {which}: first {t1-t0:.1f}s warm {t3-t2:.1f}s -> {n_trans/(t3-t2)/1000:.0f}k trans/s")
