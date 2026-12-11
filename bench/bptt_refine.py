"""Hybrid differentiable discovery: truncated backprop-through-time refinement.

Black-box CMA explores globally but wastes most of its budget on random
directions; the inner loop is already differentiable in principle.  This module
refines rule parameters with exact gradients: run K-TB inner steps with
stop-gradient (cheap), then TB steps with full backprop, differentiating a
validation-regret loss back through TB unrolled inner updates into the rule.
"""
import sys, pickle, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, agent as compact_agent, meta_train, mdps
from nanodisco.envgroups import GROUP_CONFIGS, make_group_batch, init_agent_for_group
from nanodisco.core import Adam
from nanodisco.mdp_validate import zero_hidden_regret_soft_hard, modal_returns

def run(rp, memconfig, gname="base16", fam="stoch", K=150, TB=5, steps=30, lr=0.001,
        B=24, HID=64, seed=12345, meta_seed=0, log=True):
    g = [x for x in GROUP_CONFIGS if x["name"] == gname][0]
    SCEN = 4
    arrays, qtab, vtab, init_obs = make_group_batch(seed, g, SCEN, B, families=[fam])  # scen8 variance reduction test
    ap = init_agent_for_group(g, seed=100, hidden=HID, obs_dim=17)
    S, A, H = g["num_states"], g["num_actions"], g["horizon"]
    env = dict(arrays)
    env.update({"batch_size": B, "num_states": S, "num_actions": A, "horizon": H,
                "obs_dim": arrays["embed"].shape[-1] + 1, "transition": None})
    def env_step(rng, state, action):
        return mdps.step(rng, state, action, env)
    # qtab/vtab/env here are per-scenario; validation_fn defined inside one_run
    rngs = jax.random.split(jax.random.PRNGKey(555), (SCEN, K, H))

    def one_run(rule_params, arr, qt, vt, x0, rngs_s):
        env_s = dict(arr)
        env_s.update({"batch_size": B, "num_states": S, "num_actions": A, "horizon": H,
                      "obs_dim": arr["embed"].shape[-1] + 1, "transition": None})
        def env_step_s(rng, state, action):
            return mdps.step(rng, state, action, env_s)
        def validation_fn(p):
            soft, hard = zero_hidden_regret_soft_hard(p, env_s, qt, vt, A, HID, stride=4)
            mr = modal_returns(p, env_s, A, HID)
            modal = jnp.mean(jnp.array(vt)[:, 0, :] - mr) / env_s["horizon"]
            return -(0.25 * soft + 0.25 * hard + 0.5 * modal)
        es, obs = x0
        rm = rule_episodic.initial_memory(12, B, **memconfig)
        h0 = compact_agent.initial_state(B, HID)
        os0 = Adam.init(ap)
        carry, vals1 = meta_train.scan_online_inner_updates_adam_curve(
            ap, os0, rule_params, rm, env_step_s, es, obs, h0, rngs_s[:K - TB], A, HID, 1e-2,
            validation_fn, y_cost=0.0, z_cost=0.0, inner_backprop=False,
            rule_impl=rule_episodic, validation_stride=5)
        p, osx, esx, obsx, hx, memx = carry
        p, osx, obsx, hx, memx = jax.tree.map(jax.lax.stop_gradient, (p, osx, obsx, hx, memx))
        esx = jax.tree.map(jax.lax.stop_gradient, esx)
        carry2, vals2 = meta_train.scan_online_inner_updates_adam_curve(
            p, osx, rule_params, memx, env_step_s, esx, obsx, hx, rngs_s[K - TB:], A, HID, 1e-2,
            validation_fn, y_cost=0.0, z_cost=0.0, inner_backprop=True,
            rule_impl=rule_episodic, validation_stride=1)
        return carry2[0], validation_fn(carry2[0]), jnp.concatenate([vals1, vals2])

    def loss_fn(rule_params):
        _, vf, _ = jax.vmap(lambda a, q, v, x, r: one_run(rule_params, a, q, v, x, r))(arrays, qtab, vtab, init_obs, rngs)
        return -jnp.mean(vf)

    def eval_finalfit(rule_params):  # memory-heavy but shares compile with grad path
        _, vf, _ = jax.vmap(lambda a, q, v, x, r: one_run(rule_params, a, q, v, x, r))(arrays, qtab, vtab, init_obs, rngs)
        return jnp.mean(vf)

    t0 = time.time()
    # baseline eval
    base_final = float(jax.jit(eval_finalfit)(rp))
    if log: print(f"baseline final fitness {base_final:.4f}  eval {time.time()-t0:.0f}s", flush=True)

    lg = jax.jit(jax.value_and_grad(loss_fn))
    cur = rp
    hist = [base_final]
    # proper Adam meta-optimizer: rule-param gradients are structurally
    # ill-scaled (they compound over 150 inner updates), fixed-lr steps are noise.
    m = jax.tree.map(jnp.zeros_like, cur)
    v = jax.tree.map(jnp.zeros_like, cur)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for it in range(steps):
        l, gr = lg(cur)
        # global-norm clip for stability, then Adam scaling
        gnorm = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(gr)))
        clip = jnp.minimum(1.0, 10.0 / (gnorm + 1e-9))
        gr = jax.tree.map(lambda g_: g_ * clip, gr)
        m = jax.tree.map(lambda m_, g_: b1 * m_ + (1 - b1) * g_, m, gr)
        v = jax.tree.map(lambda v_, g_: b2 * v_ + (1 - b2) * g_ ** 2, v, gr)
        t = it + 1
        cur = jax.tree.map(lambda p_, m_, v_: p_ - lr * (m_ / (1 - b1 ** t)) / (jnp.sqrt(v_ / (1 - b2 ** t)) + eps), cur, m, v)
        if it % 5 == 0 or it == steps - 1:
            fv = float(jax.jit(eval_finalfit)(cur))
            hist.append(fv)
            if log: print(f"it{it} loss {float(l):.4f} gnorm {float(gnorm):.3f} valfit {fv:.4f} t{time.time()-t0:.0f}", flush=True)
    return cur, base_final, hist

if __name__ == "__main__":
    d = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
    rp = d["rule"]
    memconfig = {"value_dim": 64, "slots": 1024}
    cur, base, hist = run(rp, memconfig, K=100, TB=3, B=16, steps=30)
    print("RESULT baseline", round(base, 4), "final hist", [round(h, 4) for h in hist])
