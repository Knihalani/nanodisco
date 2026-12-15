"""Comprehensive final validation for a rule artifact: narrow regression,
K300 stability, catch bakeoff.  Usage: python bench/final_validation.py <rule.pkl> <label> [agent_override]"""
import sys, pickle, time, json
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import jax, jax.numpy as jnp
from regression_eval import load_artifact, initial_memory, make_env
from nanodisco import mdps, rule_episodic
from nanodisco.discovery.evaluate import eval_discovered, eval_discovered_many
import nanodisco.agent as compact_agent

path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v2.pkl"
label = sys.argv[2] if len(sys.argv) > 2 else "v2"
d = pickle.load(open(path, "rb"))
rp = d.get("best_rule", d.get("rule"))
memconfig = d.get("memconfig", {"value_dim": 64, "slots": 1024})
base = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
agent = base["agents"]["default"]

out = {"label": label, "path": path}
t0 = time.time()

for K, tag in ((150, "k150"), (300, "k300")):
    for kind in ("det", "stoch", "noisy"):
        seeds = (50001, 50002, 50003)
        envs = [make_env(kind, seed) for seed in seeds]
        qv = [mdps.q_tables(env, gamma=0.99) for env in envs]
        mems = [initial_memory(memconfig, env["batch_size"]) for env in envs]
        # all seeds of one kind run as a single vmapped program (one wide launch per step)
        vals, _ = eval_discovered_many(rp, mems, agent, envs, [jnp.array(q) for q, _ in qv],
                                       [jnp.array(v) for _, v in qv], rule_episodic,
                                       inner_steps=K, seeds=[seed % 1000 for seed in seeds])
        vals_out = [float(v[-1][2]) for v in vals]
        out[f"{tag}_{kind}"] = {"mean": float(np.mean(vals_out)), "seeds": [round(v, 2) for v in vals_out]}
        print(label, tag, kind, round(np.mean(vals_out), 2), [round(v, 2) for v in vals_out], flush=True)

# catch: 2 seeds
from catch_nano_eval import run_catch
cagent = base["agents"]["catch"]
catchres = []
for seed in (0, 1):
    vals, interactions = run_catch(rp, cagent, memconfig, seed=seed, inner_steps=300)
    finite = vals[np.isfinite(vals)]
    firstpos = None
    for v, i in zip(vals, interactions):
        if np.isfinite(v) and v > 0:
            firstpos = int(i); break
    catchres.append({"seed": seed, "final": float(finite[-1]), "first_positive": firstpos, "max": float(np.max(finite))})
    print(label, "catch seed", seed, catchres[-1], flush=True)
out["catch"] = catchres
out["wall_time_s"] = time.time() - t0
json.dump(out, open(f"bench/final_validation_{label}.json", "w"), indent=1)
print("VALIDATION COMPLETE", label, round(time.time() - t0), "s", flush=True)
