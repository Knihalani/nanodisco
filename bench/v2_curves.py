"""Capture v2 learning curves (1 seed per kind) for the report bakeoff chart."""
import sys, pickle, json
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import jax.numpy as jnp
from nanodisco import mdps, rule_episodic
from nanodisco.discovery.evaluate import eval_discovered, eval_pg
from regression_eval import load_artifact, initial_memory, make_env

rp, memconfig, agent = load_artifact("artifacts/nanodisco_rule_v2.pkl")
out = {}
for kind in ("det", "stoch", "noisy"):
    env = make_env(kind, 50001)
    qtab, vtab = mdps.q_tables(env, gamma=0.99)
    mem = initial_memory(memconfig, env["batch_size"])
    vals, _ = eval_discovered(rp, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic,
                              inner_steps=150, seed=1)
    pgv = eval_pg(agent, env, jnp.array(qtab), jnp.array(vtab), inner_steps=150, seed=1)
    npg = len(pgv)
    out[kind] = {"disc": [[int(u), round(float(r), 2)] for u, _m, r, *_ in [tuple(x) for x in vals[::10]]],
                 "pg": [[int(i * 150 / max(npg - 1, 1)), round(float(row[2]), 2)] for i, row in enumerate(pgv)]}
    print(kind, "done", flush=True)
json.dump(out, open("bench/v2_curves.json", "w"))
print("saved")
