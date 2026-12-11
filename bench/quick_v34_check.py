"""Quick parallel check: v34 (wave2 snapshot, slots1024) on narrow regression + slots comparison."""
import sys, pickle, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco import mdps, rule_episodic
from nanodisco.discovery.evaluate import make_env, eval_discovered
from nanodisco.core import init_dense

seed = 50001
d1 = pickle.load(open("artifacts/nanodisco_rule_v1.pkl", "rb"))
ck33 = pickle.load(open("artifacts/cma_v33groups_ckpt.pkl", "rb"))
ck34 = pickle.load(open("/tmp/v34gen40_snapshot.pkl", "rb"))
agent = d1["agents"]["default"]

def ev(rp, slots, kind):
    env = make_env(kind, seed)
    qtab, vtab = mdps.q_tables(env, gamma=0.99)
    mem = rule_episodic.initial_memory(memory=12, batch_size=env["batch_size"], key_dim=64, value_dim=64, slots=slots)
    vals, _ = eval_discovered(rp, mem, agent, env, jnp.array(qtab), jnp.array(vtab), rule_episodic,
                              inner_steps=150, seed=seed % 1000)
    return float(vals[-1][2])

rules = {"v1": (d1["rule"], "v1"), "v33": (ck33["best_rule"], "v33"), "v34g40": (ck34["best_rule"], "v34")}
for kind in ("det", "stoch", "noisy"):
    line = [kind]
    for name, (rp, _) in rules.items():
        for slots in (512, 1024):
            line.append(f"{name}@{slots}:{ev(rp, slots, kind):.2f}")
    print(" ".join(line), flush=True)
