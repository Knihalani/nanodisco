"""Comprehensive final validation for a rule artifact: narrow regression,
K300 stability, catch bakeoff.  Usage: python bench/final_validation.py <rule.pkl> <label> [agent_override]"""
import sys, pickle, time, json
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import jax, jax.numpy as jnp
from regression_eval import load_artifact, initial_memory, make_env
from nanodisco import mdps, rule_episodic
from nanodisco.discovery.evaluate import eval_discovered, eval_discovered_many, eval_discovered_grouped
import nanodisco.agent as compact_agent

path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/nanodisco_rule_v2.pkl"
label = sys.argv[2] if len(sys.argv) > 2 else "v2"
d = pickle.load(open(path, "rb"))
rp = d.get("best_rule", d.get("rule"))
memconfig = d.get("memconfig", {"value_dim": 64, "slots": 1024})
base = pickle.load(open("artifacts/nanodisco_rule_v2.pkl", "rb"))
agent = base["agents"]["default"]

out = {"label": label, "path": path}
t0 = time.time()

import os
# ND_FVAL_FUSE (default 2):
#   1: K150 is read off the K300 run (extra validation at update 149): training
#      is scan-length independent and the rng split is prefix-stable, so it is
#      the K150 run's final score, bitwise on CPU.  3 programs (one per kind).
#   2: also the 3 kinds in ONE program (eval_discovered_grouped: kinds one after
#      another, each kind's 3 seeds vmapped as before; reward_noise becomes data).
#   3: all 9 runs in one 9-wide vmap: fastest, but float rounding differs from
#      the 3-wide programs (the inner RL amplifies it), so NOT bitwise.
#   0: legacy, separate K150 and K300 programs per kind (6 programs).
fuse = int(os.environ.get("ND_FVAL_FUSE", "2"))
if fuse not in (0, 1, 2, 3):
    raise SystemExit(f"ND_FVAL_FUSE must be 0-3, got {fuse}")
out["fval_fuse"] = fuse  # 3 is not bitwise vs 0-2 (rounding); recorded for provenance
KINDS = ("det", "stoch", "noisy")
SEEDS = (50001, 50002, 50003)
# The jitted Catch program (fuse >= 1) is independent of the MDP programs: on CPU start it
# in a thread now so its compile/execution overlaps them (ND_FVAL_OVERLAP, default 1 on
# CPU, 0 on GPU).  Same executable and inputs, so the numbers are identical.
_catch_fut = None
if fuse and os.environ.get("ND_FVAL_OVERLAP", "1" if jax.default_backend() == "cpu" else "0") == "1":
    from concurrent.futures import ThreadPoolExecutor
    from catch_nano_eval import run_catch_many as _run_catch_many
    _catch_fut = ThreadPoolExecutor(1).submit(_run_catch_many, rp, base["agents"]["catch"], memconfig,
                                              seeds=(0, 1), inner_steps=300)
runs = ((300, (("k150", 149), ("k300", 299))),) if fuse else ((150, (("k150", 149),)), (300, (("k300", 299),)))
groups = [KINDS] if fuse >= 2 else [(k,) for k in KINDS]
res = {}
for K, reads in runs:
    for kinds in groups:
        envs = [[make_env(kind, seed) for seed in SEEDS] for kind in kinds]
        qv = [[mdps.q_tables(env, gamma=0.99) for env in g] for g in envs]
        mems = [[initial_memory(memconfig, env["batch_size"]) for env in g] for g in envs]
        qs = [[jnp.array(q) for q, _ in g] for g in qv]
        vs = [[jnp.array(v) for _, v in g] for g in qv]
        extra = (149,) if fuse else ()
        if fuse == 2:  # one program, kinds via lax.map, each kind's seeds vmapped (bitwise)
            vals = eval_discovered_grouped(rp, mems, agent, envs, qs, vs, rule_episodic, inner_steps=K,
                                           seeds=[[seed % 1000 for seed in SEEDS] for _ in kinds],
                                           extra_validation=extra)
        else:
            flat = lambda xs: [x for g in xs for x in g]
            fenvs = flat(envs)
            if len(kinds) > 1:  # fuse 3: reward_noise differs per kind: make it data
                fenvs = [dict(e, reward_noise=jnp.float32(e["reward_noise"])) for e in fenvs]
            # all runs of a group as a single vmapped program (one wide launch per step)
            vals, _ = eval_discovered_many(rp, flat(mems), agent, fenvs, flat(qs), flat(vs), rule_episodic,
                                           inner_steps=K, seeds=[seed % 1000 for _ in kinds for seed in SEEDS],
                                           extra_validation=extra)
            vals = vals.reshape((len(kinds), len(SEEDS)) + vals.shape[1:])
        for tag, idx in reads:
            for ki, kind in enumerate(kinds):
                res[(tag, kind)] = [float(v[idx][2]) for v in vals[ki]]
for tag in ("k150", "k300"):
    for kind in KINDS:
        vals_out = res[(tag, kind)]
        out[f"{tag}_{kind}"] = {"mean": float(np.mean(vals_out)), "seeds": [round(v, 2) for v in vals_out]}
        print(label, tag, kind, round(np.mean(vals_out), 2), [round(v, 2) for v in vals_out], flush=True)

# catch: 2 seeds
from catch_nano_eval import run_catch, run_catch_many
cagent = base["agents"]["catch"]
catchres = []
# fuse >= 1: both seeds as one jitted program (lax.map over seeds; bitwise vs run_catch)
catch_runs = (_catch_fut.result() if _catch_fut is not None
              else run_catch_many(rp, cagent, memconfig, seeds=(0, 1), inner_steps=300) if fuse
              else [run_catch(rp, cagent, memconfig, seed=seed, inner_steps=300) for seed in (0, 1)])
for seed, (vals, interactions) in zip((0, 1), catch_runs):
    finite = vals[np.isfinite(vals)]
    firstpos = None
    for v, i in zip(vals, interactions):
        if np.isfinite(v) and v > 0:
            firstpos = int(i); break
    catchres.append({"seed": seed, "final": float(finite[-1]), "first_positive": firstpos, "max": float(np.max(finite))})
    print(label, "catch seed", seed, catchres[-1], flush=True)
out["catch"] = catchres
out["wall_time_s"] = time.time() - t0
json.dump(out, open(f"bench/final_validation_{label}.json", "w"), indent=1)
print("VALIDATION COMPLETE", label, round(time.time() - t0), "s", flush=True)
