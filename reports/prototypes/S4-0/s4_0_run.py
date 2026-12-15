"""S4-0 harness: one tiny cma_refine_groups run, dumps per-gen trace + final rule.

Usage:
  python s4_0_run.py TREE OUT.pkl ITERS [--resume SNAP.pkl] [--ckpt CKPT.pkl]
                     [--save-state] [--diag] [--legacy]
  TREE      source tree to import nanodisco from (reference HEAD+P1a or patched)
  ITERS     total generation count (range(gen0, ITERS) when resuming)
  --resume  pickle written by a previous run's out_path (snapshot with cma_state)
  --ckpt    out_path for this run (snapshot pickle written at the end)
  --legacy  call with HEAD+P1a kwargs only (no S4-0 kwargs at all)
Tiny shape: pop 6, scen 2, B 8, K 10, slots 64, 3 groups + catch, adversarial, seed 1313.
"""
import os, sys, time, pickle, argparse
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
ap = argparse.ArgumentParser()
ap.add_argument("tree"); ap.add_argument("out"); ap.add_argument("iters", type=int)
ap.add_argument("--resume"); ap.add_argument("--ckpt"); ap.add_argument("--save-state", action="store_true")
ap.add_argument("--diag", action="store_true"); ap.add_argument("--legacy", action="store_true")
ap.add_argument("--pop", type=int, default=6); ap.add_argument("--scen", type=int, default=2)
ap.add_argument("--groups", type=int, default=3); ap.add_argument("--time-limit", type=float, default=None); ap.add_argument("--no-catch", action="store_true")
ap.add_argument("--kw", default="{}", help="extra cma_refine_groups kwargs as JSON (e.g. exact_engine/batch_val_evals)")
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.tree))
import jax
jax.config.update("jax_compilation_cache_dir", os.environ.get("S40_JCACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "jcache")))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
import numpy as np
import nanodisco
assert os.path.abspath(nanodisco.__file__).startswith(os.path.abspath(a.tree)), nanodisco.__file__
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
rule_episodic.CONTRAST_DIR = True
from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
from nanodisco.discovery.blackbox_groups import cma_refine_groups

d = pickle.load(open(os.path.join(os.path.abspath(a.tree), "checkpoints", "round10_wave.pkl"), "rb"))
rule = dict(d.get("best_rule") or d["rule"])
groups = (list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS))[:a.groups]
families = ("det", "stoch", "noisy", "sparse", "chain_easy", "det_dense", "chain", "chain_hard")
kw = dict(batch=8, scen_per_group=a.scen, pop=a.pop, iters=a.iters, inner_steps=10,
          pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1], adversarial=True,
          include_catch=not a.no_catch, log=True, seed=1313, groups=groups, core_subspace_dim=0,
          families=families, out_path=a.ckpt, time_limit=a.time_limit)
import json
kw.update(json.loads(a.kw))
if not a.legacy:
  if a.resume:
    kw["resume_state"] = pickle.load(open(a.resume, "rb"))
  kw["save_cma_state"] = a.save_state
  kw["diag"] = a.diag
trace = []
t0 = time.time()
snap, info = cma_refine_groups(rule_episodic, rule, {"value_dim": 64, "slots": 64}, trace=trace, **kw)
print("wall", round(time.time() - t0, 1), "gens", len(trace), flush=True)
res = {"trace": [{k: v for k, v in t.items() if k != "t"} for t in trace],
       "rule": jax.device_get(snap["rule"]), "best_rule": jax.device_get(snap["best_rule"]),
       "hist": info["hist"], "best": info["best"], "has_cma_state": "cma_state" in snap,
       "diag": info.get("diag"), "seconds": info["seconds"], "gen_t": [t["t"] for t in trace]}
pickle.dump(res, open(a.out, "wb"))
print("DONE", a.out, flush=True)
