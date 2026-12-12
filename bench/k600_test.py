"""K600 long-horizon stability: does the v3 rule hold up at 4x training horizon?"""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax.numpy as jnp
from nanodisco import rule_episodic, mdps
from nanodisco.discovery.evaluate import make_env, eval_discovered

d = pickle.load(open("artifacts/nanodisco_rule_v3_adv.pkl", "rb"))
rp = d["rule"]; memconfig = d.get("memconfig", {"value_dim": 64, "slots": 1024})
agent = d.get("agent") or d["agents"]["default"]

def init_mem(batch):
  return rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                      value_dim=memconfig.get("value_dim", 64),
                                      slots=memconfig.get("slots", 1024))

for kind in ("det", "stoch", "noisy"):
  for seed in (50001,):
    env = make_env(kind, seed)
    qtab, vtab = mdps.q_tables(env, gamma=0.99)
    qtab, vtab = jnp.array(qtab), jnp.array(vtab)
    mem = init_mem(env["batch_size"])
    vals, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic,
                              inner_steps=600, seed=seed % 1000)
    v = np.array(vals)[:, 2]
    xs = [150, 300, 450, 599]
    print(kind, "regret at", xs, [round(float(v[i]), 2) for i in xs], flush=True)
