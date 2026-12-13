"""fp16 storage quality probe: exact regret on two cells vs fp32."""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, mdps
rule_episodic.ITER_READS = 1
rule_episodic.KEY_EMA = True
from nanodisco.discovery.evaluate import make_env, eval_discovered
from nanodisco.envgroups import make_one_env
from nanodisco import agent as compact_agent

d = pickle.load(open("artifacts/nanodisco_rule_v4.pkl", "rb"))
rp = d["rule"]

def run(dtype):
    res = {}
    for seed in (50001, 50002):
        env = make_env("stoch", seed)
        qtab, vtab = mdps.q_tables(env, gamma=0.99)
        qtab, vtab = jnp.array(qtab), jnp.array(vtab)
        agent = compact_agent.init_params(jax.random.PRNGKey(100 + seed), env["obs_dim"], env["num_actions"],
                                          hidden=64, latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)
        mem = rule_episodic.initial_memory(memory=12, batch_size=env["batch_size"], key_dim=64, value_dim=64, slots=1024, storage_dtype=dtype)
        vals, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic, inner_steps=150, seed=seed % 1000)
        res.setdefault("std_stoch", []).append(float(np.array(vals)[-1][2]))
    for seed in (61001, 61002):
        env = make_one_env("stoch", seed, 24, 16, 4, 20, obs_dim=160, embed_mode="concentrated")
        qtab, vtab = mdps.q_tables(env, gamma=0.99)
        qtab, vtab = jnp.array(qtab), jnp.array(vtab)
        agent = compact_agent.init_params(jax.random.PRNGKey(200 + seed), env["obs_dim"], env["num_actions"],
                                          hidden=64, latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)
        mem = rule_episodic.initial_memory(memory=12, batch_size=env["batch_size"], key_dim=64, value_dim=64, slots=1024, storage_dtype=dtype)
        vals, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic, inner_steps=150, seed=seed % 1000)
        res.setdefault("hidim_stoch", []).append(float(np.array(vals)[-1][2]))
    return res

for dtype, name in ((jnp.float32, "fp32"), (jnp.float16, "fp16")):
    r = run(dtype)
    print(name, {k: round(float(np.mean(v)), 3) for k, v in r.items()}, flush=True)
print("FP16 QUALITY DONE")
