"""Post-run validation sequence: v33 groups artifact vs v1 artifact across the
heterogeneous suite, with tuned PG and no-learning baselines.  Writes results json."""
import sys, pickle, time, json
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco import mdps, rule_episodic
from nanodisco.envgroups import GROUP_CONFIGS, FAMILIES, make_one_env, init_agent_for_group
from nanodisco.discovery.evaluate import eval_discovered, eval_pg
from nanodisco.mdp_validate import modal_returns

def load(path):
    d = pickle.load(open(path, "rb"))
    return d["rule"], d.get("memconfig", {"value_dim": 64, "slots": 512})

v33_ckpt = sys.argv[1] if len(sys.argv) > 1 else "artifacts/cma_v33groups_ckpt.pkl"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 50001

ck = pickle.load(open(v33_ckpt, "rb"))
rules = {
    "v1": load("artifacts/nanodisco_rule_v1.pkl"),
    "v33": (ck.get("best_rule", ck.get("rule")), ck.get("memconfig", {"value_dim": 64, "slots": 512})),
}
results = {}
t0 = time.time()
for g in GROUP_CONFIGS:
    agent = init_agent_for_group(g, seed=100, hidden=64, obs_dim=17)
    for fi, fam in enumerate(FAMILIES):
        env = make_one_env(fam, seed + 31 * fi + 7 * len(g["name"]), 24,
                           g["num_states"], g["num_actions"], g["horizon"])
        qtab, vtab = mdps.q_tables(env, gamma=0.99)
        qtab, vtab = jnp.array(qtab), jnp.array(vtab)
        cell = {}
        for name, (rp, memconfig) in rules.items():
            mem = rule_episodic.initial_memory(memory=12, batch_size=24, key_dim=64,
                                               value_dim=memconfig.get("value_dim", 64),
                                               slots=memconfig.get("slots", 512))
            vals, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic,
                                      inner_steps=150, seed=seed % 1000)
            cell[name] = float(vals[-1][2])
        pgv = eval_pg(agent, env, qtab, vtab, inner_steps=150, seed=seed % 1000)
        cell["pg"] = float(pgv[-1][2])
        mr0 = modal_returns(agent, env, g["num_actions"], 64)
        cell["nolearn"] = float(np.mean(np.array(vtab)[:, 0, :] - np.array(mr0)))
        results[f"{g['name']}/{fam}"] = cell
        print(f"{g['name']:9s}/{fam:11s} v1 {cell['v1']:5.2f} v33 {cell['v33']:5.2f} pg {cell['pg']:5.2f} nl {cell['nolearn']:5.2f}  ({time.time()-t0:.0f}s)", flush=True)
json.dump(results, open("bench/postrun_validation.json", "w"), indent=1)
v1n = np.mean([c["v1"] / c["nolearn"] for c in results.values()])
v33n = np.mean([c["v33"] / c["nolearn"] for c in results.values()])
pgn = np.mean([c["pg"] / c["nolearn"] for c in results.values()])
wins = sum(1 for c in results.values() if c["v33"] < c["v1"])
print(f"\nnormalised regret: v1 {v1n:.3f} v33 {v33n:.3f} pg {pgn:.3f}; v33 beats v1 in {wins}/{len(results)} cells")
