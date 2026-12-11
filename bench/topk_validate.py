"""Validate top-k sparse retrieval: quality parity + throughput measurement."""
import sys, pickle, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import jax, jax.numpy as jnp
from regression_eval import load_artifact, initial_memory, make_env
from nanodisco import mdps, rule_episodic
from nanodisco.discovery.evaluate import eval_discovered

rp, memconfig, agent = load_artifact("artifacts/nanodisco_rule_v2.pkl")

for topk in (0, 16, 8):
    rule_episodic.TOPK = topk
    vals_out = []
    for seed in (50001,):
        env = make_env("stoch", seed)
        qtab, vtab = mdps.q_tables(env, gamma=0.99)
        mem = initial_memory(memconfig, env["batch_size"])
        t0 = time.time()
        vals, _ = eval_discovered(rp, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic,
                                  inner_steps=150, seed=seed % 1000)
        dt = time.time() - t0
        vals_out.append(float(vals[-1][2]))
    env = make_env("stoch", 50001)
    ntrans = 150 * env["horizon"] * env["batch_size"]
    print(f"topk{topk}: stoch regret {np.mean(vals_out):.2f} | {dt:.0f}s incl compile ({ntrans/dt/1000:.0f}k trans/s)", flush=True)
