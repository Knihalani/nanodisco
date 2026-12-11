"""Neutral-init correctness: ACCUM_WRITE with theta=2.0 must reproduce legacy eval exactly."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import numpy as np
import jax.numpy as jnp
from regression_eval import load_artifact, initial_memory, make_env
from nanodisco import mdps, rule_episodic
from nanodisco.discovery.evaluate import eval_discovered

rp, memconfig, agent = load_artifact("artifacts/nanodisco_rule_v2.pkl")
rp = dict(rp)
rp["accum_theta"] = jnp.array(2.0, dtype=jnp.float32)
rp["accum_rate"] = jnp.array(-4.0, dtype=jnp.float32)

def eval_once(mode):
    rule_episodic.ACCUM_WRITE = mode
    env = make_env("stoch", 50001)
    qtab, vtab = mdps.q_tables(env, gamma=0.99)
    mem = initial_memory(memconfig, env["batch_size"])
    vals, _ = eval_discovered(rp, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic,
                              inner_steps=100, seed=1)
    return float(vals[-1][2])

legacy = eval_once(False)
accum = eval_once(True)
print(f"RESULT legacy {legacy:.4f} accum-neutral {accum:.4f} diff {abs(legacy-accum):.5f}")
