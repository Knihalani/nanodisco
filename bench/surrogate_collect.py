"""Collect surrogate training data: (head perturbation, full learning curve) pairs."""
import sys, pickle, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco import compilecache
compilecache.enable()
from jax.flatten_util import ravel_pytree
from nanodisco import rule_episodic, agent as compact_agent, meta_train, mdps
from nanodisco.envgroups import GROUP_CONFIGS, make_group_batch, init_agent_for_group
from nanodisco.core import Adam
from nanodisco.discovery.blackbox_cma import HEAD_KEYS
from nanodisco.mdp_validate import zero_hidden_regret_soft_hard, modal_returns

K = 150
B = 24
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
key_scale_groups, key_scale_width = 4, 16

d = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
base_rule = d["rule"]
memconfig = {"value_dim": 64, "slots": 1024}

init_heads = {k: base_rule[k] for k in HEAD_KEYS if k in base_rule}
init_heads["pi_scale_group"] = jnp.ones((len(pi_scale_pieces),), dtype=jnp.float32)
init_heads["key_scale_group"] = jnp.ones((key_scale_groups,), dtype=jnp.float32)
flat0, unflat = ravel_pytree(init_heads)
D = int(flat0.size)

def expand_pi_scale(g):
    return jnp.concatenate([jnp.full((n,), g[i], dtype=jnp.float32) for i, n in enumerate(pi_scale_pieces)])

def with_head(v):
    hd = unflat(jnp.array(v, dtype=jnp.float32))
    pg = hd.pop("pi_scale_group"); kg = hd.pop("key_scale_group")
    return base_rule | hd | {
      "pi_in_scale": expand_pi_scale(pg),
      "key_in_scale": jnp.concatenate([jnp.full((key_scale_width,), kg[i], dtype=jnp.float32) for i in range(key_scale_groups)])}

# two representative cells: base16/stoch and chainlike/det
CELLS = [("base16", "stoch"), ("chainlike", "det")]
HID = 64

def make_cell(gname, fam, scen=4, seed=12345):
    g = [x for x in GROUP_CONFIGS if x["name"] == gname][0]
    arrays, qtab, vtab, init_obs = make_group_batch(seed, g, scen, B, families=[fam])
    ap = init_agent_for_group(g, seed=100, hidden=HID, obs_dim=17)
    return g, arrays, qtab, vtab, init_obs, ap

cell_data = [make_cell(gn, fam) for gn, fam in CELLS]

def one_curve(headv, arrays, qtab, vtab, init_obs, rngs, ap, g):
    rp = with_head(headv)
    es, obs = init_obs
    S, A, H = g["num_states"], g["num_actions"], g["horizon"]
    env = dict(arrays)
    env.update({"batch_size": B, "num_states": S, "num_actions": A, "horizon": H,
                "obs_dim": arrays["embed"].shape[-1] + 1, "transition": None})
    rm = rule_episodic.initial_memory(12, B, **memconfig)
    h0 = compact_agent.initial_state(B, HID)
    os0 = Adam.init(ap)
    def env_step(rng, state, action):
        return mdps.step(rng, state, action, env)
    def validation_fn(p):
        soft, hard = zero_hidden_regret_soft_hard(p, env, qtab, vtab, A, HID, stride=4)
        mr = modal_returns(p, env, A, HID)
        modal = jnp.mean(jnp.array(vtab)[:, 0, :] - mr) / env["horizon"]
        return -(0.25 * soft + 0.25 * hard + 0.5 * modal)
    finals, vals = meta_train.scan_online_inner_updates_adam_curve(
        ap, os0, rp, rm, env_step, es, obs, h0, rngs, A, HID, 1e-2,
        validation_fn, y_cost=0.0, z_cost=0.0, inner_backprop=False,
        rule_impl=rule_episodic, validation_stride=5)
    return vals

def _cell_curves_impl(headvs, ci):
    g, arrays, qtab, vtab, init_obs, ap = cell_data[ci]
    T = g["horizon"]
    rngs = jax.random.split(jax.random.PRNGKey(555 + ci), (arrays["embed"].shape[0], K, T))
    # vmap over scenarios then over population
    def one_scen(e, q, v, x, r):
        return jax.vmap(lambda hv: one_curve(hv, e, q, v, x, r, ap, g))(headvs)
    curves = jax.vmap(one_scen)(arrays, qtab, vtab, init_obs, rngs)  # (scen, pop, K/stride)
    return jnp.mean(curves, axis=0)  # mean over scenarios -> (pop, npts)

cell_curves = [jax.jit(lambda hv, ci=ci: _cell_curves_impl(hv, ci)) for ci in range(len(CELLS))]

# sample perturbations
rng = np.random.default_rng(7)
NCAND = 256
headvs = []
for i in range(NCAND):
    scale = rng.choice([0.04, 0.08, 0.15], p=[0.4, 0.4, 0.2])
    headvs.append(np.array(flat0) + scale * rng.standard_normal(D))
headvs = np.array(headvs, dtype=np.float32)

t0 = time.time()
all_curves = []
BATCHPOP = 32
for ci in range(len(CELLS)):
    cc = []
    for b0 in range(0, NCAND, BATCHPOP):
        chunk = jnp.array(headvs[b0:b0 + BATCHPOP])
        out = cell_curves[ci](chunk)
        cc.append(np.array(out))
        print(f"cell{ci} batch {b0//BATCHPOP+1}/{NCAND//BATCHPOP} done {time.time()-t0:.0f}s", flush=True)
    all_curves.append(np.concatenate(cc, axis=0))  # (NCAND, npts)

np.savez("bench/surrogate_data.npz", headvs=headvs, curves=np.stack(all_curves, axis=1),
         cells=np.array([f"{g}/{f}" for g, f in CELLS]))
print("saved", time.time() - t0, "s, shape", np.stack(all_curves, axis=1).shape)
