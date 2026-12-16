"""How much free width does the device have at discovery shape?  Groups-CMA s/gen vs population size.

  python bench/gpu_width.py [--pops 8,24,64,128] [--scen 6] [--batch 24] [--inner 150] [--bve 0,1]
                            [--groups base16,fewact,hidim] [--catch 1] [--slots 1024] [--out reports/gpu_width.jsonl]

For each (pop, batch_val_evals) it runs cma_refine_groups twice in one process with a warm
compile cache (iters=A then iters=B, default 2 and 4) and reports s/gen = (wall_B - wall_A) / (B - A),
so compile and setup cancel.  On a launch-bound GPU, s/gen grows much more slowly than pop: the
ratio s/gen(pop) / s/gen(8) vs pop/8 is the free width that bigger populations or several packed
CMA lineages could use.  Also prints lanes = pop * scen * batch per term program.
Hists are printed so runs can be compared for equality across devices/flags.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--pops", default="8,24,64,128")
  ap.add_argument("--bve", default="0,1", help="batch_val_evals values to try")
  ap.add_argument("--scen", type=int, default=6)
  ap.add_argument("--batch", type=int, default=24)
  ap.add_argument("--inner", type=int, default=150)
  ap.add_argument("--slots", type=int, default=1024)
  ap.add_argument("--groups", default="base16,fewact,hidim")
  ap.add_argument("--catch", type=int, default=1)
  ap.add_argument("--iters", default="2,4")
  ap.add_argument("--m1", type=int, default=0,
                  help="1 = round-12 M1 objective flags (late_mode min, term_norm z, family_rotation, "
                       "agent_init per_scenario, adv_scale_invariant); CE follows the ND_CE_* env vars")
  ap.add_argument("--agent-init", default=None, help="override agent_init (fixed|per_scenario)")
  ap.add_argument("--out", default="reports/gpu_width.jsonl")
  a = ap.parse_args()

  import jax
  import nanodisco.compilecache as cc
  cc.enable()
  from nanodisco import rule_episodic
  rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1; rule_episodic.CONTRAST_DIR = True
  from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
  from nanodisco.discovery.blackbox_groups import cma_refine_groups
  G = {g["name"]: g for g in list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)}
  groups = [G[n] for n in a.groups.split(",")]
  d = pickle.load(open("checkpoints/round11_wave.pkl", "rb"))
  rule = dict(d.get("best_rule") or d["rule"])
  ia, ib = (int(x) for x in a.iters.split(","))
  dev = str(jax.devices()[0])
  print("device", dev, "jax", jax.__version__, flush=True)

  extra = {}
  if a.m1:
    extra = dict(late_mode="min", term_norm="z", family_rotation=True, agent_init="per_scenario",
                 adv_scale_invariant=True)
  if a.agent_init:
    extra["agent_init"] = a.agent_init

  def run(pop, bve, iters):
    t0 = time.time()
    _, info = cma_refine_groups(rule_episodic, rule, {"value_dim": 64, "slots": a.slots}, batch=a.batch,
                                scen_per_group=a.scen, pop=pop, iters=iters, inner_steps=a.inner, groups=groups,
                                pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1], adversarial=True,
                                include_catch=bool(a.catch), log=False, seed=0, core_subspace_dim=0, rotate_every=2,
                                batch_val_evals=bool(bve), **extra)
    return time.time() - t0, [round(float(x), 6) for x in info["hist"]]

  for bve in (int(x) for x in a.bve.split(",")):
    base = None  # ratios are per batch_val_evals setting: s/gen(pop) / s/gen(first pop)
    for pop in (int(x) for x in a.pops.split(",")):
      run(pop, bve, 1)  # compile (and fill the persistent cache) outside the timed pair
      wa, _ = run(pop, bve, ia)
      wb, hist = run(pop, bve, ib)
      spg = (wb - wa) / (ib - ia)
      if base is None:
        base = (pop, spg)
      rec = {"device": dev, "pop": pop, "batch_val_evals": bve, "scen": a.scen, "batch": a.batch, "inner": a.inner,
             "slots": a.slots, "groups": a.groups, "catch": a.catch, "lanes_per_term": pop * a.scen * a.batch,
             "s_per_gen": round(spg, 3), "cost_ratio_vs_first": round(spg / base[1], 3),
             "pop_ratio_vs_first": round(pop / base[0], 3), "hist": hist, "xla_flags": os.environ.get("XLA_FLAGS", ""),
             "m1": a.m1, "extra": {k: str(v) for k, v in extra.items()}, "ce_plan": int(rule_episodic.CE_PLAN),
             "ce_env": {k: v for k, v in os.environ.items() if k.startswith("ND_CE_")}}
      print("WIDTH", json.dumps(rec), flush=True)
      with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
  main()
