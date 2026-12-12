"""Dump full regret curves (nano + pg) for an artifact — for report charts."""
import sys, time, pickle, json
import numpy as np
import jax.numpy as jnp
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import rule_episodic, mdps
from nanodisco.discovery.evaluate import make_env, eval_discovered, eval_pg

art = sys.argv[1]
out = sys.argv[2]
seeds = (50001, 50002, 50003)
d = pickle.load(open(art, "rb"))
rp = d["rule"]
memconfig = d.get("memconfig", {"value_dim": 64, "slots": 1024})
agent = d.get("agent") or d["agents"]["default"]

XS = list(range(0, 150, 10)) + [149]  # scan indices validated (stride 10) — update count = index + 1

def init_mem(batch):
  return rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                      value_dim=memconfig.get("value_dim", 64),
                                      slots=memconfig.get("slots", 1024))

curves = {}
for kind in ("det", "stoch", "noisy"):
  nano_seeds, pg_seeds = [], []
  for seed in seeds:
    env = make_env(kind, seed)
    qtab, vtab = mdps.q_tables(env, gamma=0.99)
    qtab, vtab = jnp.array(qtab), jnp.array(vtab)
    mem = init_mem(env["batch_size"])
    vals, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic,
                              inner_steps=150, seed=seed % 1000)
    nano_seeds.append([float(vals[i][2]) for i in XS])
    pgv = eval_pg(agent, env, qtab, vtab, inner_steps=150, seed=seed % 1000)
    pg_seeds.append([float(pgv[j][2]) for j in range(len(XS))])
  xs_out = [i + 1 for i in XS]
  curves[kind] = {
    "x": xs_out,
    "nano": [float(np.mean([c[j] for c in nano_seeds])) for j in range(len(XS))],
    "pg": [float(np.mean([c[j] for c in pg_seeds])) for j in range(len(XS))],
  }
  print(kind, "done final", curves[kind]["nano"][-1], "pg", curves[kind]["pg"][-1], flush=True)
json.dump(curves, open(out, "w"))
print("CURVES DUMPED", out)
