"""Wave 7: pixel-inclusive strict polish, warm from v2.

Zero-shot transfer to MinAtar is weak; adapt the rule with focused strict
pressure on a small mixture of cheap pixel envs, mirroring the catch recipe.
Monitored against narrow-MDP regression afterwards for breadth cost.
"""
import sys, pickle, time
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import jax, jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from nanodisco import rule_episodic, agent as compact_agent, meta_train, pixelenvs
from nanodisco.core import Adam
from nanodisco.discovery.blackbox_cma import HEAD_KEYS
from nanodisco.discovery.blackbox_catchfocus import strict_aggregate

K = 100
BATCH = 32
HORIZON = 20
PIXEL_ENVS = ("Freeway-MinAtar", "Breakout-MinAtar", "Asterix-MinAtar")

ck = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
base_rule = dict(ck["rule"])
memconfig = {"value_dim": 64, "slots": 1024}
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

# per-env static setup
envs = {}
agents = {}
for name in PIXEL_ENVS:
    env = pixelenvs.make_env(name, BATCH, HORIZON)
    envs[name] = env
    agents[name] = compact_agent.init_params(jax.random.PRNGKey(600), env["obs_dim"], env["num_actions"],
                                             hidden=64, latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)
    print(name, "obs_dim", env["obs_dim"], "A", env["num_actions"], flush=True)

eval_envs = {n: pixelenvs.make_env(n, 32, HORIZON) for n in PIXEL_ENVS}
probes = {n: pixelenvs.make_greedy_eval(eval_envs[n], 64, envs[n]["num_actions"]) for n in PIXEL_ENVS}
mems = {n: rule_episodic.initial_memory(12, BATCH, key_dim=64, value_dim=64, slots=1024) for n in PIXEL_ENVS}

def env_fitness(headv, name, seed):
    rp = with_head(headv)
    env = envs[name]
    A = env["num_actions"]
    agent = agents[name]
    def env_step(rng, state, action):
        return env["step"](rng, state, action)
    carry, obs = env["reset"](jax.random.PRNGKey(2000 + seed))
    h = compact_agent.initial_state(BATCH, 64)
    rngs = jax.random.split(jax.random.PRNGKey(3000 + seed), (K, HORIZON))
    validation_fn = lambda p: probes[name](p)
    finals, vals = meta_train.scan_online_inner_updates_adam_curve(
        agent, Adam.init(agent), rp, mems[name], env_step, carry, obs, h, rngs, A, 64, 1e-2,
        validation_fn, y_cost=0.0, z_cost=0.0, inner_backprop=False,
        rule_impl=rule_episodic, validation_stride=5)
    return strict_aggregate(vals)

def popfitness(headvs, seed):
    # headvs: (pop, D) — vmap per env, mean across envs
    per_env = []
    for n in PIXEL_ENVS:
        f = jax.vmap(lambda hv: env_fitness(hv, n, seed))(headvs)
        per_env.append(f)
    return sum(per_env) / len(per_env)

popfitness = jax.jit(popfitness, static_argnums=(1,))
fitness = jax.jit(lambda hv, seed: env_fitness(hv, "Freeway-MinAtar", seed) * 0 +
                  sum(env_fitness(hv, n, seed) for n in PIXEL_ENVS) / len(PIXEL_ENVS), static_argnums=(1,))

def snapshot(mean, bestmean):
    return {"rule": jax.device_get(with_head(mean)), "best_rule": jax.device_get(with_head(bestmean)),
            "initial_rule": jax.device_get(base_rule), "memconfig": dict(memconfig)}

# CMA (diagonal-free full covariance like wave5)
pop = 12; iters = 40
mean = np.array(flat0, dtype=np.float64); sigma = 0.06; C = np.eye(D)
mu = pop // 4
weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); weights = weights / np.sum(weights)
mueff = 1.0 / np.sum(weights ** 2)
cc = (4.0 + mueff / D) / (D + 4.0 + 2.0 * mueff / D); cs = (mueff + 2.0) / (D + mueff + 5.0)
c1 = 2.0 / ((D + 1.3) ** 2 + mueff)
cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((D + 2.0) ** 2 + mueff))
ds = 1.0 + 2.0 * max(0.0, np.sqrt((mueff - 1.0) / (D + 1.0)) - 1.0) + cs
chiN = np.sqrt(D) * (1.0 - 1.0 / (4.0 * D) + 1.0 / (21.0 * D ** 2))
pc = np.zeros(D); ps = np.zeros(D); rng = np.random.default_rng(321)
best = -1e9; bestmean = mean.copy(); t0 = time.time()
print("compile pixel fitness dim", D, flush=True)
print("initial", float(fitness(jnp.array(mean, dtype=jnp.float32), 0)), flush=True)

out_path = "artifacts/cma_v39pixel_ckpt.pkl"
for gen in range(iters):
    C = (C + C.T) / 2.0
    eigval, eigvecs = np.linalg.eigh(C); eigval = np.maximum(eigval, 1e-12)
    Dhalf = np.sqrt(eigval)
    z = rng.standard_normal((pop, D)); y = z @ (eigvecs * Dhalf).T
    x = mean + sigma * y
    seed = gen % 5
    fits = np.array(popfitness(jnp.array(x, dtype=jnp.float32), seed))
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
    center = float(fitness(jnp.array(mean, dtype=jnp.float32), 99))
    elite = float(fitness(jnp.array(x[order[0]], dtype=jnp.float32), 99))
    if elite > best: best = elite; bestmean = x[order[0]].copy()
    if center > best: best = center; bestmean = mean.copy()
    if gen in (0, 1, 2, 5, 10, 20, 30, 39):
        print(gen, "center", round(center, 4), "eliteval", round(elite, 4), "trainmax", round(float(fits[order[0]]), 4), "sigma", round(sigma, 4), "best", round(best, 4), "elapsed", round(time.time() - t0, 1), flush=True)
    if (gen + 1) % 10 == 0:
        pickle.dump(snapshot(mean, bestmean), open(out_path, "wb"))
    if time.time() - t0 > 4800:
        break
pickle.dump(snapshot(mean, bestmean), open(out_path, "wb"))
print("done", time.time() - t0, "best", best)
