"""Needle/chain validation: exact regret on held-out chain MDPs + zero-shot control env probe.
Usage: python bench/fval_chain.py <artifact_or_checkpoint.pkl>"""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.ITER_READS = 1
rule_episodic.KEY_EMA = True
from nanodisco.discovery.evaluate import eval_discovered
from nanodisco import agent as compact_agent, mdps

path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v4.pkl"
d = pickle.load(open(path, "rb"))
rule_episodic.apply_artifact_arch(d)
rp = d.get("best_rule") or d["rule"]

results = {}
for cl, label in ((4, "chain4"), (6, "chain6"), (8, "chain8")):
    finals = []
    for seed in (72001, 72002):
        env = mdps.init_chain(24, 16, 4, 20, 24, seed, chain_len=cl)
        qtab, vtab = mdps.q_tables(env, gamma=0.99)
        qtab, vtab = jnp.array(qtab), jnp.array(vtab)
        agent = compact_agent.init_params(jax.random.PRNGKey(400 + seed), env["obs_dim"], env["num_actions"],
                                          hidden=64, latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)
        mem = rule_episodic.initial_memory(memory=12, batch_size=24, key_dim=64, value_dim=64, slots=1024)
        v, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic, inner_steps=150, seed=seed % 1000)
        arr = np.array(v)
        finals.append(float(arr[-1][2]))
    results[label] = finals
    print(label, "final regret:", [round(x, 3) for x in finals], flush=True)
print("CHAIN FVAL DONE")
