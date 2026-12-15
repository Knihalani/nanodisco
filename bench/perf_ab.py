"""Interleaved A/B of the inner loops: a baseline commit vs the working tree, on THIS machine.

Works on CPU or GPU (e.g. the T4). The same harness (this checkout's bench/perf_gate.py)
runs against both code versions, alternating, so drift and contention hit both equally.
Quality is checked base-vs-current on the same hardware with perf_gate's tolerances.

  python bench/perf_ab.py                              # CPU, base = original pre-optimization commit
  python bench/perf_ab.py --platform cuda --rounds 3 --batches 64,512,2048
  python bench/perf_ab.py --base <commit> --only discrete

On a shared GPU it sets XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 (override with --mem-fraction) and
runs one process at a time; nothing is left running afterwards.
Prints per-batch median transitions/s for base and current and the speedup.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
ORIGINAL = "1d73ad4"  # last commit before any throughput work


def run_gate(tree, harness, platform, mem_fraction, args_list, out, xla_flags=None):
  env = dict(os.environ, JAX_PLATFORMS=platform, XLA_PYTHON_CLIENT_MEM_FRACTION=str(mem_fraction),
             XLA_PYTHON_CLIENT_PREALLOCATE="false")
  if xla_flags:
    env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + xla_flags).strip()
  cmd = [sys.executable, harness, "--json-out", out] + args_list
  r = subprocess.run(cmd, cwd=tree, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
  if r.returncode != 0:
    tail = "\n".join(r.stderr.strip().splitlines()[-15:])
    hint = (f"\nhint: out of device memory at --mem-fraction {mem_fraction}; raise it if the GPU is free"
            if "RESOURCE_EXHAUSTED" in r.stderr or "out of memory" in r.stderr.lower() else "")
    raise RuntimeError(f"gate child failed (exit {r.returncode}) in {tree}:\n{tail}{hint}")
  return json.load(open(out))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--base", default=ORIGINAL)
  ap.add_argument("--platform", default="cpu")
  ap.add_argument("--mem-fraction", type=float, default=0.1)
  ap.add_argument("--rounds", type=int, default=3)
  ap.add_argument("--batches", default="64", help="discrete batch sizes; continuous uses half of each")
  ap.add_argument("--only", choices=("discrete", "continuous"), default=None)
  ap.add_argument("--xla-flags", default=None,
                  help="XLA_FLAGS for the CURRENT tree only, e.g. GPU command-buffer/CUDA-graph experiments: "
                       "--xla-flags='--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL'. "
                       "Use --base HEAD to A/B a flag alone on unchanged code.")
  args = ap.parse_args()
  from perf_gate import compare_fp

  work = tempfile.mkdtemp(prefix="perf_ab_")
  base_tree = os.path.join(work, "base")
  subprocess.run(["git", "-C", ROOT, "worktree", "add", "--detach", "-f", base_tree, args.base],
                 check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  try:
    # identical harness for both trees
    harness = os.path.join(work, "perf_gate_ab.py")
    shutil.copy(os.path.join(ROOT, "bench", "perf_gate.py"), harness)
    shutil.copy(harness, os.path.join(base_tree, "bench", "perf_gate_ab.py"))
    shutil.copy(harness, os.path.join(ROOT, "bench", "perf_gate_ab.py"))
    results = {}
    for b in [int(x) for x in args.batches.split(",")]:
      gate_args = ["--quick", "--batch-discrete", str(b), "--batch-cont", str(max(b // 2, 1))]
      if args.only:
        gate_args += ["--only", args.only]
      rows = {"base": [], "cur": []}
      for r in range(args.rounds):
        for name, tree in (("base", base_tree), ("cur", ROOT)):
          out = os.path.join(work, f"{name}_{b}_{r}.json")
          rows[name].append(run_gate(tree, os.path.join(tree, "bench", "perf_gate_ab.py"), args.platform,
                                     args.mem_fraction, gate_args, out,
                                     args.xla_flags if name == "cur" else None))
          d = rows[name][-1]
          print(f"B{b} round {r} {name:4s} discrete {d['discrete']['tps']:9.0f} tps  "
                f"continuous {d['continuous']['tps']:9.0f} tps  [{d['backend']}]", flush=True)
      bad = compare_fp(rows["cur"][-1]["fingerprint"], rows["base"][-1]["fingerprint"])
      res = {"quality": "ok" if not bad else "MISMATCH " + ",".join(bad)}
      for w in ("discrete", "continuous"):
        mb = statistics.median(x[w]["tps"] for x in rows["base"])
        mc = statistics.median(x[w]["tps"] for x in rows["cur"])
        res[w] = {"base_tps": mb, "cur_tps": mc, "speedup": mc / mb if mb == mb and mb > 0 else float("nan")}
      results[b] = res
    print()
    for b, res in results.items():
      print(f"PERF_AB B{b} quality={res['quality']} "
            f"discrete {res['discrete']['base_tps']:.0f}->{res['discrete']['cur_tps']:.0f} "
            f"({res['discrete']['speedup']:.2f}x) continuous(B{max(b // 2, 1)}) "
            f"{res['continuous']['base_tps']:.0f}->{res['continuous']['cur_tps']:.0f} "
            f"({res['continuous']['speedup']:.2f}x)")
  finally:
    for p in (os.path.join(ROOT, "bench", "perf_gate_ab.py"),):
      if os.path.exists(p):
        os.remove(p)
    subprocess.run(["git", "-C", ROOT, "worktree", "remove", "--force", base_tree],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
  main()
