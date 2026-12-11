"""Final validation: v34 vs v33 at slots-1024 across the heterogeneous suite.
PG/nolearn baselines reused from postrun_validation.json (rule-independent)."""
import sys, pickle, time, json
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax.numpy as jnp
from nanodisco import mdps, rule_episodic
from nanodisco.envgroups import GROUP_CONFIGS, FAMILIES, make_one_env, init_agent_for_group
from nanodisco.discovery.evaluate import eval_discovered

v34path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/cma_v34wave2_ckpt.pkl"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 50001
base = json.load(open("bench/postrun_validation.json"))
ck33 = pickle.load(open("artifacts/cma_v33groups_ckpt.pkl", "rb"))
ck34 = pickle.load(open(v34path, "rb"))
rules = {"v33@1024": ck33["best_rule"], "v34@1024": ck34["best_rule"]}
results = {}
t0 = time.time()
for g in GROUP_CONFIGS:
    agent = init_agent_for_group(g, seed=100, hidden=64, obs_dim=17)
    for fi, fam in enumerate(FAMILIES):
        key = f"{g['name']}/{fam}"
        env = make_one_env(fam, seed + 31 * fi + 7 * len(g["name"]), 24,
                           g["num_states"], g["num_actions"], g["horizon"])
        qtab, vtab = mdps.q_tables(env, gamma=0.99)
        cell = {"pg": base[key]["pg"], "nolearn": base[key]["nolearn"]}
        for name, rp in rules.items():
            mem = rule_episodic.initial_memory(memory=12, batch_size=24, key_dim=64, value_dim=64, slots=1024)
            vals, _ = eval_discovered(rp, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic,
                                      inner_steps=150, seed=seed % 1000)
            cell[name] = float(vals[-1][2])
        results[key] = cell
        print(f"{key:22s} v33 {cell['v33@1024']:5.2f} v34 {cell['v34@1024']:5.2f} pg {cell['pg']:5.2f} nl {cell['nolearn']:5.2f} ({time.time()-t0:.0f}s)", flush=True)
json.dump(results, open("bench/final_validation.json", "w"), indent=1)
a = np.mean([c["v33@1024"] / c["nolearn"] for c in results.values()])
b = np.mean([c["v34@1024"] / c["nolearn"] for c in results.values()])
p = np.mean([c["pg"] / c["nolearn"] for c in results.values()])
wins = sum(1 for c in results.values() if c["v34@1024"] < c["v33@1024"])
print(f"\nnormalised: v33@1024 {a:.3f} v34@1024 {b:.3f} pg {p:.3f}; v34 beats v33 in {wins}/30 cells")
