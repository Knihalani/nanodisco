"""Decouple convergence factors: same env stream, varied agent init — does memorychain
convergence follow the agent initialization or the environment stream?
If agent-init: deployment recipe = try K inits, keep best (converts 25-50% -> 75-90%)."""
import sys, pickle, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import numpy as np
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco import pixelenvs, agent as compact_agent, meta_train
from nanodisco.core import Adam

art = pickle.load(open("artifacts/nanodisco_rule_v10.pkl", "rb"))
rule_episodic.apply_artifact_arch(art)
rp = art["rule"]; memconfig = art["memconfig"]

def run_with_keys(env_name, agent_key, env_key, inner_steps=400, batch=32, horizon=20):
    env = pixelenvs.make_env(env_name, batch, horizon)
    obs_dim, A, hidden = env["obs_dim"], env["num_actions"], 64
    agent = compact_agent.init_params(agent_key, obs_dim, A, hidden=hidden,
                                      latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)
    mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                       value_dim=memconfig["value_dim"], slots=memconfig["slots"])
    eval_env = pixelenvs.make_env(env_name, 32, horizon)
    greedy_fn = pixelenvs.make_greedy_eval(eval_env, hidden, A)
    carry, obs = env["reset"](env_key)
    h = compact_agent.initial_state(batch, hidden)
    rngs = jax.random.split(jax.random.PRNGKey(42), (inner_steps, horizon))  # same rng stream always
    finals, vals = meta_train.scan_online_inner_updates_adam_curve(
        agent, Adam.init(agent), rp, mem, env["step"], carry, obs, h, rngs, A, hidden, 1e-2,
        lambda p: greedy_fn(p), y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_episodic,
        validation_stride=25)
    return np.asarray(vals)

# fixed env key across all runs; only agent init varies
env_key = jax.random.PRNGKey(1000)
for akey_seed in [500, 501, 502, 503]:
    vals = run_with_keys("MemoryChain-bsuite", jax.random.PRNGKey(akey_seed), env_key)
    tail = vals[-4:]
    print(f"agent-key {akey_seed} (same env+rng stream): final4 {tail.mean():.4f} peak {vals.max():.4f}", flush=True)
print("INITFACTOR DONE", flush=True)
