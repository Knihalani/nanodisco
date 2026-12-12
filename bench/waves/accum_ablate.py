"""Decisive cheap test: does evidence-accumulation help at all?  Sweep theta/rate
post-hoc on the current best rule and measure narrow regression."""
import sys, pickle
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import numpy as np
import jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.ACCUM_WRITE = True
from regression_eval import initial_memory, make_env
from nanodisco import mdps
from nanodisco.discovery.evaluate import eval_discovered

d = pickle.load(open("checkpoints/accum_wave.pkl", "rb"))
rp = dict(d["best_rule"])
base = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
agent = base["agents"]["default"]
memconfig = {"value_dim": 64, "slots": 1024}

def eval_suite(rule, seeds=(50001, 50002)):
    out = {}
    for kind in ("det", "stoch", "noisy"):
        vals_out = []
        for seed in seeds:
            env = make_env(kind, seed)
            qtab, vtab = mdps.q_tables(env, gamma=0.99)
            mem = initial_memory(memconfig, env["batch_size"])
            vals, _ = eval_discovered(rule, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic,
                                      inner_steps=150, seed=seed % 1000)
            vals_out.append(float(vals[-1][2]))
        out[kind] = round(float(np.mean(vals_out)), 2)
    return out

for theta, rate in [(2.0, -4.0), (0.9, -1.5), (0.7, -1.5), (0.5, -1.0), (0.9, -3.0)]:
    rp2 = dict(rp)
    rp2["accum_theta"] = jnp.array(theta, dtype=jnp.float32)
    rp2["accum_rate"] = jnp.array(rate, dtype=jnp.float32)
    print(f"theta {theta} rate {rate}: {eval_suite(rp2)}", flush=True)
