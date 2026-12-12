"""Confirm slots-2048 capacity benefit on stoch/noisy too, plus catch onset."""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax.numpy as jnp
from nanodisco import rule_episodic, mdps
from nanodisco.discovery.evaluate import make_env, eval_discovered

d = pickle.load(open("artifacts/nanodisco_rule_v3_adv.pkl", "rb"))
rp = d["rule"]
agent = d.get("agent") or d["agents"]["default"]

for kind in ("stoch", "noisy"):
  for slots in (1024, 2048):
    def init_mem(batch):
      return rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                          value_dim=64, slots=slots)
    env = make_env(kind, 50001)
    qtab, vtab = mdps.q_tables(env, gamma=0.99)
    qtab, vtab = jnp.array(qtab), jnp.array(vtab)
    mem = init_mem(env["batch_size"])
    vals, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic,
                              inner_steps=600, seed=1)
    v = np.array(vals)[:, 2]
    xs = [150, 300, 450, 599]
    print(f"{kind} slots{slots} regret at", xs, [round(float(v[i]), 2) for i in xs], flush=True)
