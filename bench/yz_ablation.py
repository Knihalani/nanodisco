"""Quick ablation: does enabling y/z regression channels at deployment help the
shipped artifact (whose y/z heads still carry oracle-bootstrap training)?"""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax.numpy as jnp
from nanodisco import mdps, rule_episodic
from nanodisco.discovery.evaluate import make_env, eval_discovered

d = pickle.load(open("artifacts/nanodisco_rule_v1.pkl", "rb"))
rp, agent = d["rule"], d["agents"]["default"]
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 50001
for kind in ("det", "stoch", "noisy"):
  env = make_env(kind, seed)
  qtab, vtab = mdps.q_tables(env, gamma=0.99)
  line = [kind]
  for yz in (0.0, 0.3, 1.0):
    mem = rule_episodic.initial_memory(memory=12, batch_size=env["batch_size"], key_dim=64, value_dim=64, slots=512)
    vals, _ = eval_discovered(rp, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic,
                              inner_steps=150, seed=seed % 1000, y_cost=yz, z_cost=yz)
    line.append(f"yz={yz}: {float(vals[-1][2]):.2f}")
  print(" ".join(line), flush=True)
