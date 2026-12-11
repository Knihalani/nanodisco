"""Memory-capacity diagnostic: eval the same rule artifact at several slot counts.

Rule parameters are slot-count-agnostic (attention over slots is size-independent),
so this cleanly tests whether memory capacity/eviction is a binding constraint.
"""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax.numpy as jnp
from nanodisco import mdps, rule_episodic
from nanodisco.discovery.evaluate import make_env, eval_discovered

art = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v1.pkl"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 50001
d = pickle.load(open(art, "rb"))
rp, agent = d["rule"], d["agents"]["default"]
for kind in ("det", "stoch"):
    env = make_env(kind, seed)
    qtab, vtab = mdps.q_tables(env, gamma=0.99)
    line = [kind]
    for slots in (256, 512, 1024, 2048):
        mem = rule_episodic.initial_memory(memory=12, batch_size=env["batch_size"], key_dim=64, value_dim=64, slots=slots)
        vals, _ = eval_discovered(rp, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic,
                                  inner_steps=150, seed=seed % 1000)
        line.append(f"s{slots}: {float(vals[-1][2]):.2f}")
    print(" ".join(line), flush=True)
