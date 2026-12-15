"""Where does device time go?  Kernel-level profile of groups-CMA discovery (or any short workload).

  python bench/gpu_profile.py [--pop 8] [--scen 6] [--batch 24] [--inner 150] [--groups base16,fewact,hidim]
                              [--catch 1] [--top 30] [--dir /tmp/nd_prof]

Runs one untimed generation (compile + warm), then traces 2 generations with jax.profiler
(create_perfetto_trace=True, no extra packages needed) and aggregates the device events of the
perfetto JSON by kernel name and by coarse category:
  gemm   : cuBLAS/cutlass matmul kernels (gemm, sgemm, cutlass, dot)
  fusion : XLA-generated fused elementwise/reduction kernels (loop_*, input_*, fusion*, reduce*)
  copy   : memcpy/memset (including device<->host predicate copies of while/cond loops)
  scatter/gather/sort/rng : as named
  other  : everything else
Prints PROFILE lines: total device-busy time, wall time of the traced span (busy/wall = device
utilisation; low utilisation = launch/host bound), kernel launch count and mean kernel duration
(short kernels = launch-latency bound), the category split, and the top-N kernels.
On CPU the trace has no device stream; the script then reports host op events instead (still
useful as a smoke test).
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import pickle
import sys
import time

# On a T4 (jax 0.12.1) tracing with XLA command buffers on segfaults inside
# execute_sharded (exit 139, seen twice); the trace is only usable with them off.
# Set before jax is imported; an explicit command-buffer setting in XLA_FLAGS wins.
if "--xla_gpu_enable_command_buffer" not in os.environ.get("XLA_FLAGS", ""):
  os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_command_buffer=").strip()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

CATS = (("gemm", ("gemm", "cutlass", "cublas", "dot", "matmul", "xmma")),
        ("copy", ("memcpy", "memset", "copy")),
        ("scatter", ("scatter",)), ("gather", ("gather",)), ("sort", ("sort",)),
        ("rng", ("rng", "threefry", "philox")),
        ("fusion", ("fusion", "loop_", "input_", "reduce", "wrapped_", "triton")))


def category(name):
  n = name.lower()
  for cat, keys in CATS:
    if any(k in n for k in keys):
      return cat
  return "other"


def summarise(trace_file, top):
  with gzip.open(trace_file, "rt") if trace_file.endswith(".gz") else open(trace_file) as f:
    tr = json.load(f)
  ev = tr["traceEvents"] if isinstance(tr, dict) else tr
  procs = {}
  for e in ev:
    if e.get("ph") == "M" and e.get("name") == "process_name":
      procs[e["pid"]] = e["args"].get("name", "")
  dev_pids = {p for p, n in procs.items() if "/device:" in n.lower() and "cpu" not in n.lower()}
  host_mode = not dev_pids
  if host_mode:  # CPU backend: report host XLA op events (smoke test)
    dev_pids = {p for p, n in procs.items() if "host" in n.lower() or "cpu" in n.lower()} or set(procs)
  xs = [e for e in ev if e.get("ph") == "X" and e.get("pid") in dev_pids and "dur" in e]
  if not xs:
    print("PROFILE no events found; processes:", sorted(set(procs.values()))[:20], flush=True)
    return
  t_lo = min(e["ts"] for e in xs); t_hi = max(e["ts"] + e["dur"] for e in xs)
  by_name = collections.Counter(); cnt = collections.Counter(); by_cat = collections.Counter()
  for e in xs:
    by_name[e["name"]] += e["dur"]; cnt[e["name"]] += 1; by_cat[category(e["name"])] += e["dur"]
  # device-busy = union of intervals (streams can overlap)
  iv = sorted((e["ts"], e["ts"] + e["dur"]) for e in xs)
  busy, cur_s, cur_e = 0.0, iv[0][0], iv[0][1]
  for s, e in iv[1:]:
    if s > cur_e:
      busy += cur_e - cur_s; cur_s, cur_e = s, e
    else:
      cur_e = max(cur_e, e)
  busy += cur_e - cur_s
  wall = t_hi - t_lo
  tot = sum(by_cat.values())
  print("PROFILE " + json.dumps({"mode": "host" if host_mode else "device", "events": len(xs),
                                 "busy_ms": round(busy / 1e3, 1), "span_ms": round(wall / 1e3, 1),
                                 "utilisation": round(busy / wall, 3),
                                 "mean_kernel_us": round(tot / len(xs), 2),
                                 "processes": sorted({procs[p] for p in dev_pids})[:6]}), flush=True)
  print("PROFILE_CATS " + json.dumps({k: round(v / tot, 3) for k, v in by_cat.most_common()}), flush=True)
  for name, d in by_name.most_common(top):
    print(f"PROFILE_TOP {d / tot:6.3f} {d / 1e3:9.1f}ms n={cnt[name]:7d} mean={d / cnt[name]:8.1f}us "
          f"[{category(name)}] {name[:110]}", flush=True)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--pop", type=int, default=8)
  ap.add_argument("--scen", type=int, default=6)
  ap.add_argument("--batch", type=int, default=24)
  ap.add_argument("--inner", type=int, default=150)
  ap.add_argument("--slots", type=int, default=1024)
  ap.add_argument("--groups", default="base16,fewact,hidim")
  ap.add_argument("--catch", type=int, default=1)
  ap.add_argument("--top", type=int, default=30)
  ap.add_argument("--dir", default="/tmp/nd_prof")
  ap.add_argument("--summarise", default=None, help="only summarise an existing perfetto trace file")
  a = ap.parse_args()
  if a.summarise:
    summarise(a.summarise, a.top)
    return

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
  print("device", jax.devices()[0], "jax", jax.__version__, flush=True)

  def run(iters):
    t0 = time.time()
    cma_refine_groups(rule_episodic, rule, {"value_dim": 64, "slots": a.slots}, batch=a.batch,
                      scen_per_group=a.scen, pop=a.pop, iters=iters, inner_steps=a.inner, groups=groups,
                      pi_scale_pieces=[32, 32, 32, 1, 1, 1, 8, 64, 64, 64, 1, 1], adversarial=True,
                      include_catch=bool(a.catch), log=False, seed=0, core_subspace_dim=0, rotate_every=2)
    return time.time() - t0

  run(1)  # compile + warm, untraced
  os.makedirs(a.dir, exist_ok=True)
  opts = jax.profiler.ProfileOptions()
  opts.python_tracer_level = 0  # device kernels + XLA host ops only (python frames swamp the trace)
  opts.host_tracer_level = 1
  with jax.profiler.trace(a.dir, create_perfetto_trace=True, profiler_options=opts):
    w = run(2)
  print(f"PROFILE_WALL traced 2-gen run {w:.2f}s (includes setup; profiling adds overhead)", flush=True)
  files = sorted(glob.glob(os.path.join(a.dir, "**", "*.trace.json.gz"), recursive=True), key=os.path.getmtime)
  if not files:
    print("PROFILE no perfetto trace written under", a.dir, flush=True)
    return
  print("PROFILE_FILE", files[-1], flush=True)
  summarise(files[-1], a.top)


if __name__ == "__main__":
  main()
