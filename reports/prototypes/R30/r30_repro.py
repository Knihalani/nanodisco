# usage: ND_CE_PLAN=0|1 python r30_repro.py TREE ALPHA [GROUP] [NSCEN] [K]  -> per-scenario final modal regret
import sys, os, pickle
tree = os.path.abspath(sys.argv[1]); sys.path.insert(0, tree); os.chdir(tree)
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
ALPHA = float(sys.argv[2]); GN = sys.argv[3] if len(sys.argv) > 3 else "base16"
NS = int(sys.argv[4]) if len(sys.argv) > 4 else 6; K = int(sys.argv[5]) if len(sys.argv) > 5 else 150
import numpy as np, jax, jax.numpy as jnp
from nanodisco import rule_episodic as RI, mdps, agent as A, meta_train
RI.KEY_EMA = True; RI.ITER_READS = 2
from nanodisco.core import Adam
from nanodisco.mdp_validate import modal_returns
from nanodisco.envgroups import make_group_batch, init_agent_for_group, GROUP_CONFIGS, HIGHDIM_GROUPS
g = {x["name"]: x for x in list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)}[GN]
art = pickle.load(open("artifacts/nanodisco_rule_v11exp.pkl", "rb")); RI.apply_artifact_arch(art)
rp = dict(art.get("best_rule") or art["rule"]); rp["ce_alpha"] = jnp.float32(ALPHA)
B, HID = 16, 64; S, Aa, H = g["num_states"], g["num_actions"], g["horizon"]
kw = dict(ce_num_actions=Aa, ce_desc_dim=Aa * 32) if RI.CE_PLAN else {}
rm = RI.initial_memory(12, B, key_dim=64, value_dim=64, slots=1024, **kw)
fams = tuple(("det", "stoch", "noisy")[i % 3] for i in range(NS))
regs = []
for i in range(NS):
  arrays, qtab, vtab, init_obs = make_group_batch(990001 + 17 * i, g, 1, B, families=(fams[i],))
  sq = lambda t: jax.tree.map(lambda x: x[0], t)
  arrays, qtab, vtab, init_obs = sq(arrays), sq(qtab), sq(vtab), sq(init_obs)
  ap = init_agent_for_group(g, seed=900 + i, hidden=HID, obs_dim=g.get("obs_dim", 16) + 1)
  rngs = jax.random.split(jax.random.PRNGKey(5000 + i), (K, H))
  env = dict(arrays); env.update({"batch_size": B, "num_states": S, "num_actions": Aa, "horizon": H,
                                  "obs_dim": arrays["embed"].shape[-1] + 1, "transition": None})
  es, obs = init_obs
  def env_step(rng, st, a): return mdps.step(rng, st, a, env)
  def vfn(p):
    mr = modal_returns(p, env, Aa, HID)
    return -jnp.mean(jnp.array(vtab)[:, 0, :] - mr)
  run = jax.jit(lambda ap, rngs: meta_train.scan_online_inner_updates_adam_curve(
      ap, Adam.init(ap), rp, rm, env_step, es, obs, A.initial_state(B, HID), rngs, Aa, HID, 1e-2,
      vfn, y_cost=0.0, z_cost=0.0, inner_backprop=False, rule_impl=RI, validation_stride=5)[1])
  vals = np.array(run(ap, rngs)); regs.append(float(-vals[-1]))
print("REGS", GN, "CE" if RI.CE_PLAN else "off", ALPHA, " ".join(f"{r!r}" for r in regs), "mean", np.mean(regs))
