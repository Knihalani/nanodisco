"""Fixed-stream holdout evaluation of a continuous rule checkpoint.

The meta-training log uses CRN-resampled streams each iteration, so cross-iter
comparisons are noise-dominated.  This evaluates FIXED noise streams (same rng
every time) so the trend is real.  Runs small and cheap alongside training.

Usage: python bench/holdout_eval.py <rule_ckpt.pkl> [batch] [inner_steps]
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
from nanodisco import contmdps, contenvs
from bench.cont_bptt import make_meta_objective, HORIZON


def main():
  path = sys.argv[1] if len(sys.argv) > 1 else "artifacts/contbptt_phys2.pkl.ckpt"
  batch = int(sys.argv[2]) if len(sys.argv) > 2 else 24
  inner_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 16
  inner_lr = 1e-2

  art = pickle.load(open(path, "rb"))
  rparams = art.get("rule", art)

  import os
  envs = []
  for k, s in (("cbanditd", 0), ("ctrack", 0)):
    envs.append((k, contmdps.make_env(k, batch, horizon=HORIZON, act_dim=4, seed=s)))
  for name in os.environ.get("PHYS_ENVS", "halfcheetah").split(","):
    e = dict(contenvs.make_env(name.strip(), batch, horizon=HORIZON))
    e["opt_reward"] = 0.0
    envs.append((name.strip(), e))

  print(f"holdout eval of {path}")
  for k, e in envs:
    obj = jax.jit(make_meta_objective(e, batch, inner_steps, inner_lr))
    vals = []
    for seed in (777, 778):
      v = obj(rparams, jax.random.PRNGKey(seed))
      vals.append(float(v))
    print(f"  {k}: fixed-stream objective {np.mean(vals):.4f} (seeds {vals[0]:.4f}, {vals[1]:.4f})  [negative = positive validation reward]", flush=True)


if __name__ == "__main__":
  main()
