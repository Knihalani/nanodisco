"""Cost of the ND_FITNESS validation modes at production group shape (B24, K150, slots 1024).

Per group: per-validation-point CPU time + HLO flops/bytes/launches (perf_counts.analyze), and
end-to-end one-scenario fitness time for MODES (none = training only).
Env: K, MODES, LLGROUPS (comma list), VALONLY=1, COUNT=1, OUT.
"""
import os, sys, time, json, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TREE); sys.path.insert(0, TREE + '/bench')
from jax._src.random import threefry2x32 as _tf
from jax._src.interpreters import mlir as _mlir
_mlir.register_lowering(_tf.threefry2x32_p, _tf._threefry2x32_lowering_rule, platform="cpu")
import numpy as np, jax, jax.numpy as jnp
from perf_counts import analyze
from nanodisco import rule_episodic, mdps, meta_train, agent as ca
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1; rule_episodic.CONTRAST_DIR = True
from nanodisco.core import Adam
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS, make_group_batch, init_agent_for_group
from nanodisco.mdp_validate import (zero_hidden_regret_soft_hard, modal_returns, zero_hidden_policy_all,
                                    exact_policy_regret, all_states_soft_hard)

K = int(os.environ.get("K", "150")); B = 24; HID = 64
MODES = os.environ.get("MODES", "none,prod,exact_auc,exact_auc_mix").split(",")
GROUPS = list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)
only = os.environ.get("LLGROUPS")
if only: GROUPS = [g for g in GROUPS if g["name"] in only.split(",")]
d = pickle.load(open(TREE + "/artifacts/nanodisco_rule_v11exp.pkl", "rb")); rule = d["rule"]
fams = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")

def vfn(mode, env, qtab, vtab, A):
  def f(p):
    if mode == "none": return 1e-9 * jnp.sum(p["heads"]["w"])
    if mode == "exact_auc": return -exact_policy_regret(p, env, vtab, A, HID)
    if mode == "exact_only_policy": return jnp.sum(zero_hidden_policy_all(p, env, A, HID))
    if mode == "exact_auc_mix":
      probs = zero_hidden_policy_all(p, env, A, HID)
      ex = exact_policy_regret(p, env, vtab, A, HID, probs=probs); _, hard = all_states_soft_hard(probs, qtab, vtab)
    else:
      soft, hard = zero_hidden_regret_soft_hard(p, env, qtab, vtab, A, HID, stride=4)
    mr = modal_returns(p, env, A, HID)
    modal = jnp.mean(jnp.array(vtab)[:, 0, :] - mr) / env["horizon"]
    return -((0.25 * ex if mode != "prod" else 0.25 * soft) + 0.25 * hard + 0.5 * modal)
  return f

def tmed(fn, args, n):
  out = fn(*args); jax.block_until_ready(out); ts = []
  for _ in range(n):
    t0 = time.perf_counter(); jax.block_until_ready(fn(*args)); ts.append(time.perf_counter() - t0)
  return float(np.median(ts))

res = {}
for g in GROUPS:
  S, A, H = g["num_states"], g["num_actions"], g["horizon"]
  arrays, qtab, vtab, init_obs = make_group_batch(4242, g, 1, B, families=fams)
  arrays = {k: v[0] for k, v in arrays.items()}; qtab = qtab[0]; vtab = vtab[0]
  es, obs = init_obs[0][0], init_obs[1][0]
  env = dict(arrays); env.update({"batch_size": B, "num_states": S, "num_actions": A, "horizon": H,
                                  "obs_dim": arrays["embed"].shape[-1] + 1, "transition": None})
  ap = init_agent_for_group(g, seed=101, hidden=HID, obs_dim=17)
  rm = rule_episodic.initial_memory(12, B, value_dim=64, slots=1024)
  rngs = jax.random.split(jax.random.PRNGKey(7), (K, H))
  r = {}
  for mode in MODES:
    f = vfn(mode, env, qtab, vtab, A)
    jf = jax.jit(f)
    if mode != "none":
      L, F, Bt = analyze(jf.lower(ap).compile().as_text())
      r[mode + "_val"] = dict(sec=tmed(jf, (ap,), 20), flops=F, bytes=Bt, launches=L)
    if os.environ.get("VALONLY"): continue
    def fit(rp, ap=ap, f=f):
      _, vals = meta_train.scan_online_inner_updates_adam_curve(
          ap, Adam.init(ap), rp, rm, lambda k, s, a: mdps.step(k, s, a, env), es, obs,
          ca.initial_state(B, HID), rngs, A, HID, 1e-2, f, y_cost=0.0, z_cost=0.0,
          inner_backprop=False, rule_impl=rule_episodic, validation_stride=5)
      return jnp.nanmean(vals)
    jfit = jax.jit(fit)
    t0 = time.perf_counter(); jfit(rule).block_until_ready(); comp = time.perf_counter() - t0
    r[mode + "_fit"] = dict(sec=tmed(jfit, (rule,), 3), first=comp)
    if os.environ.get("COUNT"):
      L, F, Bt = analyze(jfit.lower(rule).compile().as_text())
      r[mode + "_fitcount"] = dict(flops=F, bytes=Bt, launches=L)
  res[g["name"]] = r
  print(g["name"], json.dumps(r), flush=True)
json.dump(res, open(os.environ.get("OUT", "/dev/stdout"), "w"), indent=1)
