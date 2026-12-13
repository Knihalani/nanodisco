"""Does the sparse-goal hole exist empirically? v4 exact regret on goal-family MDPs."""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, mdps
rule_episodic.ITER_READS = 1
rule_episodic.KEY_EMA = True
from nanodisco.discovery.evaluate import eval_discovered
from nanodisco.envgroups import make_one_env
from nanodisco import agent as compact_agent

d = pickle.load(open("artifacts/nanodisco_rule_v4.pkl", "rb"))
rp = d["rule"]
mem_cfg = dict(memory=12, key_dim=64, value_dim=64, slots=1024)

for fam in ("goal", "goal_hard", "goal_stoch", "stoch"):
    vals = []
    for seed in (71001, 71002):
        env = make_one_env(fam, seed, 24, 16, 4, 20)
        qtab, vtab = mdps.q_tables(env, gamma=0.99)
        qtab, vtab = jnp.array(qtab), jnp.array(vtab)
        agent = compact_agent.init_params(jax.random.PRNGKey(300 + seed), env["obs_dim"], env["num_actions"],
                                          hidden=64, latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)
        mem = rule_episodic.initial_memory(batch_size=env["batch_size"], **mem_cfg)
        v, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic, inner_steps=150, seed=seed % 1000)
        arr = np.array(v)
        vals.append((float(arr[5][2]), float(arr[-1][2])))  # regret at inner 5 (early) and final
    print(fam, "regret early/final:", [(round(a,3), round(b,3)) for a,b in vals], flush=True)
print("GOAL PROBE DONE")
