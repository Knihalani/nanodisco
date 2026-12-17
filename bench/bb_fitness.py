"""Blackbox fitness eval: deploy a rule variant on hopper+ant, measure post-deployment velocity.
Usage: python bench/bb_fitness.py RULE_PKL OUT_JSON [scalar_key=val ...]
Fitness = hopper_vel + ant_vel (mean last-150 velocity, batch-64 rollout, fixed seeds).
"""
import sys, os, pickle, time, json
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import numpy as np
import jax, jax.numpy as jnp
from nanodisco.compilecache import enable as enable_compile_cache
enable_compile_cache()
from nanodisco import contenvs, cont_train, rule_cont, agent_cont
from nanodisco.cont_train import Adam

BATCH, INNER, HORIZON = 128, 600, 20
HIDDEN, NUM_PROBES, MEMVEC, VALUE_DIM, SLOTS, KEY_DIM = 96, 16, 12, 64, 128, 32

def deploy_and_measure(env_name, rp, seed=None):
    if seed is None:
        seed = int(os.environ.get("BB_SEED", "0"))
    env = contenvs.make_env(env_name, batch=BATCH, horizon=HORIZON)
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    aparams = agent_cont.init_params(k1, env["obs_dim"], env["act_dim"], num_probes=NUM_PROBES, hidden=HIDDEN, latent=8, rank=8, key_dim=KEY_DIM)
    memory = rule_cont.initial_memory(MEMVEC, BATCH, key_dim=64, value_dim=VALUE_DIM, slots=SLOTS)
    opt = Adam.init(aparams)
    env_state, obs = env["reset"](k2)
    astate = agent_cont.initial_state(BATCH, HIDDEN)
    rngs = jax.random.split(jax.random.PRNGKey(7 + seed * 131), INNER)
    rngs = jax.vmap(lambda r: jax.random.split(r, HORIZON))(rngs)
    scan = jax.jit(lambda ap, op, rm: cont_train.scan_online_inner_updates_cont(
        ap, op, rp, rm, env["step"], env_state, obs, astate, rngs,
        env["act_dim"], HIDDEN, 2e-3, lambda p: jnp.asarray(0.0), epochs=2,
        validation_stride=INNER + 1, y_cost=0.0, z_cost=0.0))
    out = scan(aparams, opt, memory)
    co = tuple(out) if len(out) == 6 else tuple(out[0])
    jax.block_until_ready(co)
    final_agent = co[0]
    # post-hoc velocity: deterministic rollout of final agent, fresh env batch 64
    from brax import envs as brax_envs
    benv = brax_envs.create(env_name, batch_size=64, episode_length=1000, auto_reset=True)
    st = benv.reset(jax.random.PRNGKey(seed + 50))
    h0 = agent_cont.initial_state(64, HIDDEN)
    act_dim = benv.action_size
    def step(carry, r):
        s, h, phase = carry
        obs = jnp.concatenate([s.obs, jnp.full((64, 1), phase, dtype=jnp.float32)], axis=-1).astype(jnp.float32)
        o2, nh = agent_cont.forward(final_agent, h, obs, act_dim)
        ns = benv.step(s, o2["mu"])
        return (ns, nh, phase + 1.0 / 20), ns.pipeline_state.qd[:, 0]
    _, vels = jax.jit(lambda c, rs: jax.lax.scan(step, c, rs))((st, h0, jnp.float32(0.0)), jax.random.split(jax.random.PRNGKey(seed + 100), 300))
    return float(np.asarray(vels)[-150:].mean())

def main():
    rule_path, out_json = sys.argv[1], sys.argv[2]
    rp = pickle.load(open(rule_path, "rb"))
    if isinstance(rp, dict) and "rule" in rp: rp = rp["rule"]
    rp = {k: (jax.tree.map(jnp.asarray, v) if isinstance(v, dict) else jnp.asarray(v)) for k, v in rp.items()}
    overrides = {}
    for a in sys.argv[3:]:
        k, v = a.split("=")
        overrides[k] = float(v)
        rp[k] = jnp.asarray(float(v), dtype=jnp.float32)
    t0 = time.time()
    hv = deploy_and_measure("hopper", rp)
    av = deploy_and_measure("ant", rp)
    fit = hv + av
    res = {"hopper": hv, "ant": av, "fitness": fit, "overrides": overrides, "time": time.time() - t0}
    json.dump(res, open(out_json, "w"))
    print(f"FITNESS {fit:.3f} hopper {hv:.3f} ant {av:.3f} ({res['time']:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
