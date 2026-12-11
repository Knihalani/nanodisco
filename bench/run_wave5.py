"""Wave 5: catch-ONLY strict long-horizon polish warm from v34 — the proven v1 recipe."""
import sys, pickle, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from nanodisco import rule_episodic, agent as compact_agent, meta_train, catch as catch_mod
from nanodisco.core import Adam
from nanodisco.discovery.blackbox_cma import HEAD_KEYS
from nanodisco.discovery.blackbox_catchfocus import catch_greedy_eval, strict_aggregate

CATCH_K = 150
ck = pickle.load(open("artifacts/cma_v34wave2_ckpt.pkl", "rb"))
base_rule = dict(ck.get("best_rule", ck.get("rule")))
memconfig = {"value_dim": 64, "slots": 1024}
B = 32
pi_scale_pieces = [32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1]
key_scale_groups, key_scale_width = 4, 16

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

cap = compact_agent.init_params(jax.random.PRNGKey(300), 64, 3, hidden=64, latent=8, rank=8, torso=(64,), key_dim=32, key_mode=3)
crm = rule_episodic.initial_memory(12, B, **memconfig)

def catch_fitness(headv, init_esobs, rngs):
    rp = with_head(headv)
    env = catch_mod.init(B, 8, 8)
    es, obs = init_esobs
    h0 = compact_agent.initial_state(B, 64)
    os0 = Adam.init(cap)
    def env_step(rng, state, action):
        return catch_mod.step(rng, state, action, env)
    def validation_fn(p):
        return catch_greedy_eval(p, 64) - 1.0
    finals, vals = meta_train.scan_online_inner_updates_adam_curve(
        cap, os0, rp, crm, env_step, es, obs, h0, rngs, 3, 64, 1e-2,
        validation_fn, y_cost=0.0, z_cost=0.0, inner_backprop=False,
        rule_impl=rule_episodic, validation_stride=5)
    return strict_aggregate(vals)

def popfitness(headvs, init_esobs, rngs):
    return jax.vmap(lambda hh: catch_fitness(hh, init_esobs, rngs))(headvs)
popfitness = jax.jit(popfitness)
fitness = jax.jit(lambda h, x, r: catch_fitness(h, x, r))

def make_inputs(sd):
    es, obs, _, _ = catch_mod.reset(jax.random.PRNGKey(sd + 1), catch_mod.init(B, 8, 8))
    return (es, obs), jax.random.split(jax.random.PRNGKey(sd + 2), (CATCH_K, 8))

val_inputs = make_inputs(7777)
pop = 20; iters = 60
mean = np.array(flat0, dtype=np.float64); sigma = 0.08; C = np.eye(D)
mu = pop // 4
weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); weights = weights / np.sum(weights)
mueff = 1.0 / np.sum(weights ** 2)
cc = (4.0 + mueff / D) / (D + 4.0 + 2.0 * mueff / D); cs = (mueff + 2.0) / (D + mueff + 5.0)
c1 = 2.0 / ((D + 1.3) ** 2 + mueff)
cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((D + 2.0) ** 2 + mueff))
ds = 1.0 + 2.0 * max(0.0, np.sqrt((mueff - 1.0) / (D + 1.0)) - 1.0) + cs
chiN = np.sqrt(D) * (1.0 - 1.0 / (4.0 * D) + 1.0 / (21.0 * D ** 2))
pc = np.zeros(D); ps = np.zeros(D); rng = np.random.default_rng(123)
best = -1e9; bestmean = mean.copy(); t0 = time.time()
print("compile catch-only dim", D, flush=True)
print("initial", float(fitness(jnp.array(mean, dtype=jnp.float32), *val_inputs)), flush=True)

def snapshot():
    return {"rule": jax.device_get(with_head(mean)), "best_rule": jax.device_get(with_head(bestmean)),
            "initial_rule": jax.device_get(base_rule), "memconfig": dict(memconfig)}

out_path = "artifacts/cma_v37catch_ckpt.pkl"
for gen in range(iters):
    C = (C + C.T) / 2.0
    eigval, eigvecs = np.linalg.eigh(C); eigval = np.maximum(eigval, 1e-12)
    Dhalf = np.sqrt(eigval)
    z = rng.standard_normal((pop, D)); y = z @ (eigvecs * Dhalf).T
    x = mean + sigma * y
    inputs = make_inputs(5000 + (gen // 3) * 13)
    fits = np.array(popfitness(jnp.array(x, dtype=jnp.float32), *inputs))
    order = np.argsort(fits)[::-1]; sel = order[:mu]
    yw = np.sum(weights[:, None] * y[sel], axis=0)
    mean = mean + sigma * yw
    invsqrtC = (eigvecs * (1.0 / np.sqrt(eigval))) @ eigvecs.T
    ps = (1.0 - cs) * ps + np.sqrt(cs * (2.0 - cs) * mueff) * (invsqrtC @ yw)
    hs = (np.linalg.norm(ps) / np.sqrt(1.0 - (1.0 - cs) ** (2 * (gen + 1))) / chiN) < (1.4 + 2.0 / (D + 1))
    pc = (1.0 - cc) * pc + (np.sqrt(cc * (2.0 - cc) * mueff) * yw if hs else 0.0)
    artmp = y[sel]
    C = (1.0 - c1 - cmu * np.sum(weights)) * C + c1 * np.outer(pc, pc) + cmu * (artmp.T @ (weights[:, None] * artmp))
    sigma *= np.exp((cs / ds) * (np.linalg.norm(ps) / chiN - 1.0)); sigma = float(np.clip(sigma, 1e-3, 1.0))
    center = float(fitness(jnp.array(mean, dtype=jnp.float32), *val_inputs))
    elite = float(fitness(jnp.array(x[order[0]], dtype=jnp.float32), *val_inputs))
    if elite > best: best = elite; bestmean = x[order[0]].copy()
    if center > best: best = center; bestmean = mean.copy()
    if gen in (0, 1, 2, 5, 10, 20, 30, 40, 50):
        print(gen, "center", round(center, 4), "eliteval", round(elite, 4), "trainmax", round(float(fits[order[0]]), 4), "sigma", round(sigma, 4), "best", round(best, 4), "elapsed", round(time.time() - t0, 1), flush=True)
    if (gen + 1) % 10 == 0:
        pickle.dump(snapshot(), open(out_path, "wb"))
    if time.time() - t0 > 2400:
        break
pickle.dump(snapshot(), open(out_path, "wb"))
print("done", time.time() - t0, "best", best)
