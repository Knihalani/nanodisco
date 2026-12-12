"""Hole-5 mechanism test: does memory value-distribution homogenize before collapse?
Tracks per-snapshot: performance, memory slot_value mean/std/min/max, key cosine.
Contrast-saturation hypothesis: once the policy is optimal, memory fills with uniformly
high-value transitions, the contrast signal vanishes, and targets degenerate."""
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
env = pixelenvs.make_env("MemoryChain-bsuite", 32, 20)
eval_env = pixelenvs.make_env("MemoryChain-bsuite", 32, 20)
greedy_fn = pixelenvs.make_greedy_eval(eval_env, 64, env["num_actions"])
agent0 = compact_agent.init_params(jax.random.PRNGKey(500), env["obs_dim"], env["num_actions"],
                                   hidden=64, latent=8, rank=8, torso=(48,), key_dim=32, key_mode=3)

for steps in (8, 16, 24, 32, 48, 64, 96):
  import copy
  a0 = copy.deepcopy(agent0)
  mem = rule_episodic.initial_memory(memory=12, batch_size=32, key_dim=64,
                                     value_dim=mc["value_dim"], slots=mc["slots"])
  carry, obs = env["reset"](jax.random.PRNGKey(1000))
  h = compact_agent.initial_state(32, 64)
  rngs = jax.random.split(jax.random.PRNGKey(42), (steps, 20))
  finals, vals = meta_train.scan_online_inner_updates_adam_curve(
      a0, Adam.init(a0), rp, mem, env["step"], carry, obs, h, rngs, env["num_actions"], 64, 1e-2,
      greedy_fn, y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=rule_episodic,
      validation_stride=100000)
  agentT, memoryT = finals[0], finals[-1]
  perf = float(greedy_fn(agentT))
  sv = np.array(memory["slot_value"]) if False else None
  # inspect available memory keys
  keys_avail = list(memoryT.keys())
  vals_arr = np.array(memoryT["slot_val"]) if "slot_val" in memoryT else None
  if vals_arr is not None:
    flat = vals_arr.reshape(-1, vals_arr.shape[-1])
    mag = np.linalg.norm(flat, axis=-1)
    live = mag > 1e-6
    vf = flat[live]
    stats = f"n {len(vf)} mean {vf.mean():.3f} std {vf.std():.3f} magmean {mag[live].mean():.3f} magstd {mag[live].std():.3f}"
  else:
    stats = "no slot_value; keys " + ",".join(keys_avail)
  print(f"steps {steps}: perf {perf:.4f} | {stats}", flush=True)
print("CONTRAST DIAG DONE", flush=True)
