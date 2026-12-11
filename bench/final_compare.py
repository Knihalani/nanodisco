"""Final comparison: strict narrow regression + breadth cells for candidate rules."""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import jax.numpy as jnp
from regression_eval import load_artifact, initial_memory, make_env
from nanodisco import mdps, rule_episodic
from nanodisco.discovery.evaluate import eval_discovered

def eval_rule(rp, memconfig, agent, seeds=(50001, 50002, 50003), inner_steps=150):
    out = {}
    for kind in ("det", "stoch", "noisy"):
        vals_out = []
        for seed in seeds:
            env = make_env(kind, seed)
            qtab, vtab = mdps.q_tables(env, gamma=0.99)
            mem = initial_memory(memconfig, env["batch_size"])
            vals, _ = eval_discovered(rp, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic,
                                      inner_steps=inner_steps, seed=seed % 1000)
            vals_out.append(float(vals[-1][2]))
        out[kind] = (float(np.mean(vals_out)), [round(v, 2) for v in vals_out])
    return out

def load_rule_pickle(path):
    d = pickle.load(open(path, "rb"))
    if "rule" in d and isinstance(d["rule"], dict) and "pi_in" in d["rule"]:
        rp = d.get("best_rule", d["rule"]) if "best_rule" in d else d["rule"]
        return rp
    return d["rule"]

if __name__ == "__main__":
    import json
    results = {}
    base = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
    memconfig = {"value_dim": 64, "slots": 1024}
    agent = base.get("agent") or base["agents"]["default"]
    results["v2"] = eval_rule(base["rule"], memconfig, agent)
    print("v2", results["v2"], flush=True)
    for name, path in [("adv_wave", "checkpoints/adv_wave.pkl")]:
        try:
            d = pickle.load(open(path, "rb"))
            rp = d.get("best_rule", d["rule"])
            results[name] = eval_rule(rp, memconfig, agent)
            print(name, results[name], flush=True)
        except FileNotFoundError:
            print(name, "not ready", flush=True)
    json.dump(results, open("bench/final_compare.json", "w"), indent=1)
