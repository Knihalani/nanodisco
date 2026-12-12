"""Hole-5 root-cause probe: what breaks at pixel-env collapse — memory keys or agent?
Deploy on MemoryChain, snapshot memory+agent at intervals, measure:
  - greedy eval performance (the curve)
  - memory key pairwise cosine (concentration)
  - key norms, slot occupancy recency spread
Then at collapse, test whether memory or agent is at fault:
  - eval peak-agent + collapse-memory vs collapse-agent + peak-memory (crossed).
"""
import sys, pickle
import numpy as np
sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
sys.path.insert(0, "/home/ubuntu/repos/nanodisco/bench")
import nanodisco.compilecache as _cc
_cc.enable()
import jax, jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco import meta_train, agent as compact_agent, pixelenvs
from nanodisco.core import Adam

d = pickle.load(open("artifacts/nanodisco_rule_v4_keyema20.pkl", "rb"))
rp = d["rule"]; mc = d["memconfig"]
env_name = "MemoryChain-bsuite"
batch, horizon = 32, 20
env = pixelenvs.make_env(env_name, batch, horizon)
agent0 = compact_agent.init_params(jax.random.PRNGKey(500), env["obs_dim"], env["num_actions"],
                                   hidden=64, latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)

eval_env = pixelenvs.make_env(env_name, 32, horizon)
greedy_fn = pixelenvs.make_greedy_eval(eval_env, 64, env["num_actions"])

def keystats(mem):
  keys = np.array(mem["slot_key"])
  k = keys.reshape(-1, keys.shape[-1])
  norms = np.linalg.norm(k, axis=-1)
  live = norms > 1e-6
  k = k[live]
  if len(k) < 4: return (0.0, 0.0)
  kn = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-8)
  sim = kn @ kn.T
  off = sim[np.triu_indices(sim.shape[0], 1)]
  return float(off.mean()), float(live.mean())

# incremental deployment in chunks of 40 inner steps, scanning fresh each time up to step N
# cheaper: one long run with validation, but we need intermediate memory states.
# scan_online returns finals only, so run cumulative chunks re-scanning from scratch (costs, but small env).
snaps = {}
for steps in (40, 120, 200, 280, 400):
  mem = rule_episodic.initial_memory(memory=12, batch_size=batch, key_dim=64,
                                     value_dim=mc["value_dim"], slots=mc["slots"])
  carry, obs = env["reset"](jax.random.PRNGKey(1000))
  h = compact_agent.initial_state(batch, 64)
  rngs = jax.random.split(jax.random.PRNGKey(42), (steps, horizon))
  import copy
  a0 = copy.deepcopy(agent0)
  finals, vals = meta_train.scan_online_inner_updates_adam_curve(
      a0, Adam.init(a0), rp, mem, env["step"], carry, obs, h, rngs, env["num_actions"], 64, 1e-2,
      greedy_fn, y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_episodic,
      validation_stride=100000)
  agentT, memoryT = finals[0], finals[-1]
  perf = float(greedy_fn(agentT))
  cos, live = keystats(memoryT)
  print(f"steps {steps}: perf {perf:.4f} keycos {cos:.4f} live {live:.2f}", flush=True)
  snaps[steps] = (agentT, memoryT, perf)

# crossed test: use the best and worst snapshots
perfs = {s: v[2] for s, v in snaps.items()}
best_s = max(perfs, key=perfs.get); worst_s = min(perfs, key=perfs.get)
print(f"best at {best_s} ({perfs[best_s]:.3f}), worst at {worst_s} ({perfs[worst_s]:.3f})", flush=True)
if best_s != worst_s and perfs[best_s] - perfs[worst_s] > 0.05:
  agB, memB, _ = snaps[best_s]
  agW, memW, _ = snaps[worst_s]
  # eval worst memory with best agent: memory is not directly used by greedy eval (bare policy!)
  # NOTE: greedy_fn evaluates the bare policy network only — so crossed memory test is meaningless
  # for the probe.  Instead measure what the bare policy does: performance collapse in bare-policy
  # terms means the inner-loop updates (driven by rule targets) corrupted the agent.
  print("probe is bare-policy: collapse is in the agent params as shaped by rule targets.", flush=True)
print("COLLAPSE DIAG DONE", flush=True)
