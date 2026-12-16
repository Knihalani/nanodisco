"""Copies / in-place check of the CE planner's carried buffers in the REAL groups-CMA discovery program,
compiled deviceless for a GPU (default: the Tesla T4 target config in bench/t4_target_config.txtpb).

  PYTHONPATH=<dir with jax_cuda12_plugin + jax_cuda12_pjrt 0.12.1> JAX_PLATFORMS=cpu \
  ND_CE_PLAN=1 ND_CE_ALPHA=3 ND_CE_WARM=1 ND_CE_SWEEPS=2 [ND_CE_CARRY=1] \
  python bench/ce_gpu_aot.py [--group base16] [--pop-gpu 24] [--scen 6] [--inner 10] [--dump DIR] [--tag NAME]

No GPU is needed: the CUDA PJRT plugin compiles against a GpuTargetConfigProto (topology="1x1x1",
target_config=...).  Steps: (1) run blackbox_groups.cma_refine_groups for one tiny generation on the CPU
(pop 2, iters 1) with jax.jit wrapped so the first call of the group program `popfitness` records its
arguments; (2) re-trace that jitted function with ShapeDtypeStructs (population axis widened to --pop-gpu)
placed on the deviceless GPU and compile it with an XLA dump; (3) report from the GPU's compiled HLO,
buffer assignment and thunk sequence:
  * every while loop (trip, kernels per body, MB per window by the ce_microbench byte model),
  * every HLO copy (any size) and every kCopy thunk (device-to-device memcpy) with bytes and executions
    per window -- a loop-carry, cond-branch or not-in-place copy of a CE table would show up here,
  * for each CE leaf shape (ce_n, ce_cent, ce_rs/ce_nr): the number of distinct buffer slices that values
    of that shape occupy.  1 slice = the whole carry chain (window-loop parameter, scatter / select /
    inner-loop results, window-loop result) lives in one buffer: updates are in place, nothing is copied.
Caveat: the T4 run uses the CUDA retrieval kernel for the agent memory reads (RETR_FUSED auto); traced
here on a CPU backend those reads are XLA ops.  The CE planner part of the program is the same.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import re
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
os.chdir(ROOT)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--group", default="base16")
  ap.add_argument("--pop-gpu", type=int, default=24)
  ap.add_argument("--scen", type=int, default=6)
  ap.add_argument("--inner", type=int, default=10, help="inner steps (window-loop trip) of the captured program")
  ap.add_argument("--target", default=os.path.join(ROOT, "bench", "t4_target_config.txtpb"))
  ap.add_argument("--dump", default="")
  ap.add_argument("--tag", default="")
  ap.add_argument("--out", default="")
  a = ap.parse_args()
  tag = a.tag or ("carry" if os.environ.get("ND_CE_CARRY") == "1" else "default")
  dump = a.dump or f"/tmp/ce_gpu_aot_{a.group}_{tag}"
  os.makedirs(dump, exist_ok=True)
  _clear(dump)
  # the persistent compile cache would skip the compile (and the dump)
  os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") +
                             f" --xla_dump_to={dump} --xla_dump_hlo_module_re=.*popfitness.* --xla_dump_hlo_as_text")
  import numpy as np
  import jax
  jax.config.update("jax_enable_compilation_cache", False)
  cap, _jit = {}, jax.jit

  class Cap:
    def __init__(self, f, *args, **kw):
      self.f, self.j = f, _jit(f, *args, **kw)

    def __call__(self, *args, **kw):
      cap.setdefault(getattr(self.f, "__name__", "?"), (self.j, args, kw))
      return self.j(*args, **kw)

    def __getattr__(self, k):
      return getattr(self.j, k)

  jax.jit = lambda f=None, *args, **kw: (lambda g: Cap(g, *args, **kw)) if f is None else Cap(f, *args, **kw)
  from nanodisco import rule_episodic
  rule_episodic.KEY_EMA = True; rule_episodic.ITER_READS = 1; rule_episodic.CONTRAST_DIR = True  # as gpu_width.py
  from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS
  from nanodisco.discovery.blackbox_groups import cma_refine_groups
  G = {g["name"]: g for g in list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)}
  d = pickle.load(open("checkpoints/round11_wave.pkl", "rb"))
  rule = dict(d.get("best_rule") or d["rule"])
  try:
    cma_refine_groups(rule_episodic, rule, {"value_dim": 64, "slots": 1024}, batch=24, scen_per_group=a.scen, pop=2,
                      iters=1, inner_steps=a.inner, groups=[G[a.group]],
                      pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1], adversarial=True, include_catch=False,
                      log=False, seed=0, core_subspace_dim=0, rotate_every=2, batch_val_evals=True)
  finally:
    jax.jit = _jit
  jf, args, kw = cap["popfitness"]
  _clear(dump)  # keep only the GPU compile's files
  from jax.experimental import topologies
  topo = topologies.get_topology_desc(platform="cuda", topology_name="", topology="1x1x1",
                                      target_config=open(a.target).read())
  sh = jax.sharding.SingleDeviceSharding(topo.devices[0])

  def sds(x, lead=None):
    shp = tuple(np.shape(x))
    shp = (lead,) + shp[1:] if lead is not None else shp
    return jax.ShapeDtypeStruct(shp, np.asarray(x).dtype if not hasattr(x, "dtype") else x.dtype, sharding=sh)
  specs = (jax.tree.map(lambda x: sds(x, a.pop_gpu), args[0]),) + tuple(jax.tree.map(sds, x) for x in args[1:])
  t0 = time.time()
  comp = jf.trace(*specs, **kw).lower(lowering_platforms=("cuda",)).compile()
  print(f"device {topo.devices[0].device_kind} (deviceless)  compile {time.time() - t0:.1f}s  "
        f"CE_PLAN={rule_episodic.CE_PLAN} WARM={rule_episodic.CE_WARM} SWEEPS={rule_episodic.CE_SWEEPS} "
        f"FAST={rule_episodic.CE_FAST} CARRY={getattr(rule_episodic, 'CE_CARRY', None)}", flush=True)
  rep = report(dump, a.inner)
  rep.update(group=a.group, tag=tag, pop_gpu=a.pop_gpu, scen=a.scen, inner=a.inner,
             ce_env={k: v for k, v in os.environ.items() if k.startswith("ND_CE_")})
  print("AOT", json.dumps(rep), flush=True)
  if a.out:
    with open(a.out, "a") as f:
      f.write(json.dumps(rep) + "\n")


def _clear(dump):
  import shutil
  for f in glob.glob(os.path.join(dump, "*")):
    shutil.rmtree(f) if os.path.isdir(f) else os.remove(f)


def report(dump, windows):
  import numpy as np
  import ce_microbench as cm
  hlo_f = glob.glob(os.path.join(dump, "*gpu_after_optimizations.txt"))[0]
  txt = open(hlo_f).read()
  comps, entry = cm.parse_hlo(txt)
  an = cm.anatomy(txt, windows, 1 << 20)
  # executions per window of every computation reachable from ENTRY
  mult = {}

  def walk(c, m):
    mult[c] = mult.get(c, 0) + m
    for i in comps.get(c, []):
      if i["op"] == "while":
        t = i["trip"] or 1
        walk(i["body"], m * t); walk(i["condition"], m * (t + 1))
      elif i["op"] == "conditional":
        for b in i.get("branches") or [i.get("true_computation"), i.get("false_computation")]:
          if b:
            walk(b, m)
      elif i["op"] in ("call", "async-start") and (i.get("to_apply") or i.get("calls")):
        walk(i.get("to_apply") or i.get("calls"), m)
  walk(entry, 1)
  loops = [{"name": lp["name"], "trip": lp["trip"], "depth": lp["depth"], "body_kernels": lp["body_kernels"],
            "MB_per_window": round(lp["body_bytes"] * (lp["trip"] or 1) * lp["exec_mult"] / windows / 2 ** 20, 1),
            "big_carry": lp["big_carry"]} for lp in an["loops"] if lp["depth"] <= 2 and lp["body_kernels"] > 0]
  copies = []
  for cname, ins in comps.items():
    if cname not in mult:
      continue
    for i in ins:
      if i["op"] in ("copy", "copy-start"):
        b = cm._nbytes(i["out_shapes"])
        copies.append({"name": i["name"], "shape": i["shape"].split("{")[0], "bytes": b,
                       "per_window": mult[cname] / windows})
  copies.sort(key=lambda c: -c["bytes"] * c["per_window"])
  shape_of = {i["name"]: i["shape"].split("{")[0] for ins in comps.values() for i in ins}
  thunk_copies = []
  meta = glob.glob(os.path.join(dump, "*thunk_metadata.txt"))
  if meta:
    m = open(meta[0]).read()
    for ann in re.findall(r'profile_annotation: "([^"]+)"\s*\n\s*thunk_id: \d+\s*\n\s*\}\s*\n\s*thunk_kind: "kCopy"', m):
      thunk_copies.append({"hlo": ann, "shape": shape_of.get(ann, "?"),
                           "bytes": cm._nbytes(cm._shapes(shape_of.get(ann, "")))})
  # buffer slices of the CE leaf shapes
  ba = glob.glob(os.path.join(dump, "*gpu_after_optimizations-buffer-assignment.txt"))[0]
  slices = defaultdict(lambda: defaultdict(list))
  alloc = None
  for line in open(ba):
    mm = re.match(r"allocation (\d+):", line)
    if mm:
      alloc = int(mm.group(1)); continue
    mm = re.match(r"\s*value: <\d+ ([^ ]+) @\d+> \(size=(\d+),offset=(\d+)\): (\w+\[[\d,]*\])", line)
    if mm and alloc is not None:
      slices[mm.group(4)][(alloc, int(mm.group(3)))].append(mm.group(1))
  ce = {}
  for shp, by in slices.items():
    dims = [int(x) for x in shp[shp.index("[") + 1:-1].split(",") if x]
    # ce_n (..,B,C,A,C), ce_cent (..,B,C,F), ce_rs/nr (..,B,C,A) with C = 64 slots
    if len(dims) >= 4 and dims[-1] == 64 and dims[-3] == 64 and len(dims) == 6:
      kind = "ce_n"
    elif len(dims) == 5 and dims[-2] == 64 and dims[-1] in (64, 128) and dims[2] == 24:
      kind = "ce_cent?"
    elif len(dims) == 5 and dims[-2] == 64 and dims[-1] in (2, 4):
      kind = "ce_rs/ce_nr"
    else:
      continue
    ce[f"{kind} {shp}"] = {"slices": len(by), "values_per_slice": [len(v) for v in by.values()],
                           "example_values": [v[:6] for v in by.values()][:4]}
  big = [c for c in copies if c["bytes"] >= (1 << 20)]
  return {"n_while": an["n_while"], "n_conditional": an["n_conditional"], "loops": loops,
          "hlo_copies_total": len(copies), "hlo_copy_bytes_per_window": sum(c["bytes"] * c["per_window"] for c in copies),
          "hlo_copies_ge_1MB": big, "thunk_kcopy": thunk_copies, "ce_buffer_slices": ce,
          "kernels_per_window": round((an["totals"].get("kernels", 0) - an["totals"].get("kernels_d0", 0)) / windows, 1)}


if __name__ == "__main__":
  main()
