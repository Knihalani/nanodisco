"""v4 validation: standard + high-dimensional concentrated-observation exact-regret cells.

The highdim cells are the decisive test of the whitening fix: same MDP families,
but observations carry a dominant shared background component (cos ~0.84) in a
160-dim space — the geometry that collapses v3's memory keys.  Held-out instances
throughout.  Usage: fval_v4.py <artifact_or_checkpoint.pkl> [slots]
"""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
from nanodisco import rule_episodic, mdps
rule_episodic.ITER_READS = 2  # active only when rule carries qrefine; legacy rules unaffected
rule_episodic.KEY_EMA = True  # v4 key pathway; legacy rules unaffected structurally (key_mean in fresh memory)
from nanodisco.discovery.evaluate import make_env, eval_discovered
from nanodisco.envgroups import make_one_env
from nanodisco import agent as compact_agent
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
from catch_nano_eval import run_catch

path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/whitened_wave.pkl"
SLOTS = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
d = pickle.load(open(path, "rb"))
rule_episodic.apply_artifact_arch(d)
rp = d.get("best_rule") or d["rule"]

def init_mem(batch):
  return rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64, value_dim=64, slots=SLOTS)

def fresh_agent(obs_dim, num_actions, seed, key_center):
  return compact_agent.init_params(jax.random.PRNGKey(seed), obs_dim, num_actions,
                                   hidden=64, latent=8, rank=8, torso=(48,),
                                   key_dim=32, key_mode=3, key_center=key_center)

KC = 0  # rule-side KEY_EMA supersedes agent-side centering
out = {"path": path, "slots": SLOTS, "key_center": KC}

# standard cells
for K in (150, 300):
  for kind in ("det", "stoch", "noisy"):
    res = []
    for seed in (50001, 50002, 50003):
      env = make_env(kind, seed)
      qtab, vtab = mdps.q_tables(env, gamma=0.99)
      qtab, vtab = jnp.array(qtab), jnp.array(vtab)
      agent = fresh_agent(env["obs_dim"], env["num_actions"], 100 + seed, KC)
      mem = init_mem(env["batch_size"])
      vals, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic, inner_steps=K, seed=seed % 1000)
      res.append(float(np.array(vals)[-1][2]))
    out[f"K{K}_{kind}"] = {"mean": float(np.mean(res)), "seeds": [round(r, 2) for r in res]}
    print(f"std K{K} {kind} {np.mean(res):.2f} {[round(r,2) for r in res]}", flush=True)

# highdim concentrated cells — held-out instances, 16 states/4 act/h20, obs 160
for K in (150,):
  for fam in ("det", "stoch", "noisy"):
    res = []
    for seed in (61001, 61002, 61003):
      env = make_one_env(fam, seed, 24, 16, 4, 20, obs_dim=160, embed_mode="concentrated")
      qtab, vtab = mdps.q_tables(env, gamma=0.99)
      qtab, vtab = jnp.array(qtab), jnp.array(vtab)
      agent = fresh_agent(env["obs_dim"], env["num_actions"], 200 + seed, KC)
      mem = init_mem(env["batch_size"])
      vals, _ = eval_discovered(rp, mem, agent, env, qtab, vtab, rule_episodic, inner_steps=K, seed=seed % 1000)
      res.append(float(np.array(vals)[-1][2]))
    out[f"hidim_K{K}_{fam}"] = {"mean": float(np.mean(res)), "seeds": [round(r, 2) for r in res]}
    print(f"hidim K{K} {fam} {np.mean(res):.2f} {[round(r,2) for r in res]}", flush=True)

# catch
cagent = None
if isinstance(d.get("agents"), dict):
  cagent = d["agents"].get("catch")
if cagent is None:
  cagent = compact_agent.init_params(jax.random.PRNGKey(300), 64, 3, hidden=64, latent=8, rank=8,
                                     torso=(48,), key_dim=32, key_mode=3, key_center=KC)
for seed in (0, 1):
  vals, interactions = run_catch(rp, cagent, {"value_dim": 64, "slots": SLOTS}, seed=seed, inner_steps=300)
  curve = [(int(i), float(v)) for v, i in zip(vals, interactions) if np.isfinite(v)]
  pos = next((x for x, v in curve if v > 0), None)
  out[f"catch{seed}"] = {"positive": pos, "final": curve[-1][1]}
  print(f"catch seed{seed}: positive {pos} final {curve[-1][1]:.3f}", flush=True)

import json, time
out["wall_time_s"] = None
name = path.split("/")[-1].replace(".pkl", "")
json.dump(out, open(f"bench/fval_v4_{name}.json", "w"), indent=1)
print("FVAL V4 DONE", flush=True)
