"""Validate v35 alone across the heterogeneous suite; compare to stored v33/v34 numbers."""
import sys, pickle, time, json
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax.numpy as jnp
from nanodisco import mdps, rule_episodic
from nanodisco.envgroups import GROUP_CONFIGS, FAMILIES, make_one_env, init_agent_for_group
from nanodisco.discovery.evaluate import eval_discovered

ck = pickle.load(open("artifacts/cma_v35wave3_ckpt.pkl", "rb"))
rp = ck["best_rule"]
prev = json.load(open("bench/final_validation.json"))
seed = 50001
results = {}
t0 = time.time()
for g in GROUP_CONFIGS:
    agent = init_agent_for_group(g, seed=100, hidden=64, obs_dim=17)
    for fi, fam in enumerate(FAMILIES):
        key = f"{g['name']}/{fam}"
        env = make_one_env(fam, seed + 31 * fi + 7 * len(g["name"]), 24,
                           g["num_states"], g["num_actions"], g["horizon"])
        qtab, vtab = mdps.q_tables(env, gamma=0.99)
        mem = rule_episodic.initial_memory(memory=12, batch_size=24, key_dim=64, value_dim=64, slots=1024)
        vals, _ = eval_discovered(rp, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic,
                                  inner_steps=150, seed=seed % 1000)
        v35 = float(vals[-1][2])
        results[key] = {"v33": prev[key]["v33@1024"], "v34": prev[key]["v34@1024"], "v35": v35,
                        "pg": prev[key]["pg"], "nolearn": prev[key]["nolearn"]}
        print(f"{key:22s} v33 {prev[key]['v33@1024']:5.2f} v34 {prev[key]['v34@1024']:5.2f} v35 {v35:5.2f} pg {prev[key]['pg']:5.2f} ({time.time()-t0:.0f}s)", flush=True)
json.dump(results, open("bench/v35_validation.json", "w"), indent=1)
for name in ("v33", "v34", "v35"):
    print(f"normalised {name}: {np.mean([c[name] / c['nolearn'] for c in results.values()]):.3f}")
print(f"v35 beats v34 in {sum(1 for c in results.values() if c['v35'] < c['v34'])}/30 cells")
