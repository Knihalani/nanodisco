"""Physics-inclusive CRN-BPTT meta-training for the continuous rule.

Extends cont_bptt.py: the inner mixture includes real brax physics envs
(halfcheetah/hopper) alongside the procedural continuous MDPs, so the rule is
meta-trained on the actual deployment distribution.  This is the direct attack
on the measured transfer failure: the contbptt6 rule improves inner-validation
on toy MDPs but does not produce locomotion learning in deployment.

Objective per stream: negative mean validation reward of the deterministic
policy after the inner run (regret-style for procedural envs that define
opt_reward).  CRN stream resampling: each iteration draws a fresh rng per
stream, so selection cannot exploit a fixed noise realisation.
"""
import sys
import time
import pickle
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, "/home/ubuntu/repos/nanodisco")
import nanodisco.compilecache as _cc
_cc.enable()
from nanodisco import contmdps, contenvs, agent_cont, rule_cont
from nanodisco.core import Adam
from bench.cont_bptt import inner_train_scan, make_meta_objective, make_meta_objective_velocity, HORIZON, HIDDEN


def make_phys_env(name, batch):
  return contenvs.make_env(name, batch, horizon=HORIZON)


def main():
  inner_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 16
  batch = int(sys.argv[2]) if len(sys.argv) > 2 else 32
  iters = int(sys.argv[3]) if len(sys.argv) > 3 else 300
  meta_lr = float(sys.argv[4]) if len(sys.argv) > 4 else 3e-3
  out = sys.argv[5] if len(sys.argv) > 5 else "artifacts/contbptt_phys.pkl"

  envs = []
  for k, s in (("cbanditd", 0), ("ctrack", 0)):
    envs.append((k, contmdps.make_env(k, batch, horizon=HORIZON, act_dim=4, seed=s), "proc"))
  import os
  for name in os.environ.get("PHYS_ENVS", "halfcheetah").split(","):
    envs.append((name, make_phys_env(name.strip(), batch), "phys"))

  art_path = os.environ.get("INIT_RULE", "artifacts/contbptt6_best.pkl")
  art = pickle.load(open(art_path, "rb"))
  base_rule = dict(art.get("rule", art))
  print(f"init rule: {art_path}")

  # physics envs have no opt_reward; objective = negative mean validation reward.
  def wrap_objective(env, kind):
    obj = make_meta_objective(env, batch, inner_steps, 1e-3)
    if kind == "phys":
      def obj_phys(rparams, rng):
        # make_meta_objective returns opt_reward - rews; with no opt_reward key
        # it KeyErrors, so reimplement sign here: probe the env dict.
        return obj(rparams, rng)
      return obj_phys
    return obj

  objectives = []
  for k, e, kind in envs:
    if "opt_reward" not in e:
      e = dict(e)
      e["opt_reward"] = 0.0  # objective becomes negative reward: maximize validation reward
    mk = make_meta_objective_velocity if kind == "phys" and os.environ.get("VELOCITY_OBJ", "1") == "1" else make_meta_objective
    objectives.append((k, jax.jit(jax.value_and_grad(mk(e, batch, inner_steps, float(os.environ.get("META_INNER_LR", "1e-2")))))))

  opt = Adam.init(base_rule)
  rparams = base_rule
  hist = []
  for it in range(iters):
    t0 = time.time()
    tot_loss = 0.0
    tot_grads = None
    per_stream = {}
    for si, (k, obj) in enumerate(objectives):
      rng = jax.random.PRNGKey(it * 131 + si * 17 + 1)  # CRN stream resampling per iter
      loss, g = obj(rparams, rng)
      per_stream[k] = float(loss)
      tot_loss += float(loss) / len(objectives)
      tot_grads = g if tot_grads is None else jax.tree.map(lambda a, b: a + b, tot_grads, g)
    tot_grads = jax.tree.map(lambda x: x / len(objectives), tot_grads)
    tot_grads = jax.tree.map(lambda x: jnp.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0) if isinstance(x, jnp.ndarray) else x, tot_grads)
    gnorm = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(tot_grads) if isinstance(x, jnp.ndarray)))
    scale = jnp.minimum(1.0, 5.0 / (gnorm + 1e-9))
    tot_grads = jax.tree.map(lambda x: x * scale, tot_grads)
    rparams, opt = Adam.update(rparams, tot_grads, opt, lr=meta_lr)
    hist.append(tot_loss)
    if it % 5 == 0 or it == iters - 1:
      print(f"iter {it}: mean obj {tot_loss:.4f} streams {per_stream} ({time.time()-t0:.0f}s)", flush=True)
      pickle.dump({"rule": jax.tree.map(lambda x: np.asarray(x), rparams), "hist": hist}, open(out + ".ckpt", "wb"))
  pickle.dump({"rule": jax.tree.map(lambda x: np.asarray(x), rparams), "hist": hist}, open(out, "wb"))
  print("done", hist[-5:])


if __name__ == "__main__":
  main()
