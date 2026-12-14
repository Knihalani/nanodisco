"""Collect full K curves for N fixed candidates x groups x scenario pool (one seed_shift)."""
import sys, os, pickle, time, json
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
import numpy as np, jax, jax.numpy as jnp
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1; rule_episodic.CONTRAST_DIR = True
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups
shift = int(sys.argv[1]); N = int(sys.argv[2]); NS = int(sys.argv[3]); KM = int(sys.argv[4]); B = int(sys.argv[5])
CH = int(sys.argv[6]) if len(sys.argv) > 6 else 8
gnames = sys.argv[7].split(",") if len(sys.argv) > 7 else ["fewact", "base16", "hidim"]
allg = {g["name"]: g for g in list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)}
groups = [allg[n] for n in gnames]
d = pickle.load(open("/home/user/nanodisco/checkpoints/round11_wave.pkl", "rb"))
rule = dict(d.get("best_rule") or d["rule"])
fams = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")
def hook(api):
  x = api["flat0"][None] + 0.08 * np.random.default_rng(777).standard_normal((N, api["D"]))
  hv = jnp.array(x, dtype=jnp.float32)
  envs = api["build_gen_envs"](0, seed_shift=shift)
  out = {}
  for g in groups:
    arrays, qtab, vtab, init_obs, rngs = envs[g["name"]]
    fresh = api["seg_fns"][g["name"]][0]
    t0 = time.time(); vs = []
    for i in range(0, N, CH):
      _, v = fresh(hv[i:i + CH], arrays, qtab, vtab, init_obs, rngs, KM)
      vs.append(np.array(v))
      print(g["name"], i, round(time.time() - t0, 1), flush=True)
    out[g["name"]] = np.concatenate(vs, 0)  # (N, NS, KM)
  pickle.dump({"curves": out, "x": x, "shift": shift, "B": B, "KM": KM, "fams": fams}, open(f"/root/exp/P2/data/curves_s{shift}_N{N}_S{NS}_K{KM}_B{B}.pkl", "wb"))
  return True
cma_refine_groups(rule_episodic, rule, {"value_dim": 64, "slots": 1024}, batch=B, scen_per_group=NS, pop=N, iters=1,
    inner_steps=KM, pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1], log=False, seed=1313, groups=groups,
    families=fams, train_scen_per_group=NS, train_inner_steps=KM, eval_hook=hook)
