"""Validate fp16 tensor-core memory retrieval is quality-neutral at deployment."""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import jax.numpy as jnp
from regression_eval import load_artifact, initial_memory, make_env
from nanodisco import mdps, rule_episodic
from nanodisco.discovery.evaluate import eval_discovered

rp, memconfig, agent = load_artifact("artifacts/nanodisco_rule_v2.pkl")
for dtype, tag in ((jnp.float32, "fp32"), (jnp.float16, "fp16")):
    vals_out = []
    for seed in (50001, 50002):
        env = make_env("stoch", seed)
        qtab, vtab = mdps.q_tables(env, gamma=0.99)
        mc = dict(memconfig) | {"storage_dtype": dtype}
        mem = initial_memory(mc, env["batch_size"])
        vals, _ = eval_discovered(rp, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic,
                                  inner_steps=150, seed=seed % 1000)
        vals_out.append(float(vals[-1][2]))
    print(f"{tag}: stoch modal regret {np.mean(vals_out):.2f} {vals_out}", flush=True)
