"""Full validation of v3 artifact at slots-2048 deployment config."""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, mdps
from nanodisco.discovery.evaluate import make_env, eval_discovered
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
from catch_nano_eval import run_catch

d = pickle.load(open("artifacts/nanodisco_rule_v3_adv.pkl", "rb"))
rp = d["rule"]
agent = d.get("agent") or d["agents"]["default"]
SLOTS = 2048

def init_mem(batch):
  return rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64, value_dim=64, slots=SLOTS)

for K in (150, 300):
  for kind in ("det", "stoch", "noisy"):
    res = []
    for seed in (50001, 50002, 50003):
      env = make_env(kind, seed)
      qtab, vtab = mdps.q_tables(env, gamma=0.99)
      qtab, vtab = jnp.array(qtab), jnp.array(vtab)
      mem = init_mem(env["batch_size"])
      vals, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic, inner_steps=K, seed=seed % 1000)
      res.append(float(np.array(vals)[-1][2]))
    print(f"2048 K{K} {kind} {np.mean(res):.2f} {[round(r,2) for r in res]}", flush=True)

cagent = d["agents"].get("catch")
for seed in (0, 1):
  vals, interactions = run_catch(rp, cagent, {"value_dim": 64, "slots": SLOTS}, seed=seed, inner_steps=300)
  curve = [(int(i), float(v)) for v, i in zip(vals, interactions) if np.isfinite(v)]
  pos = next((x for x, v in curve if v > 0), None)
  print(f"2048 catch seed{seed}: positive {pos} final {curve[-1][1]:.3f}", flush=True)
