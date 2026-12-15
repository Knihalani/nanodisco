"""Where does the inner-loop time go?  Top ops by device time, attributed to source lines.

Runs one perf_gate workload under jax.profiler, maps every traced kernel/fusion back to
its HLO instruction's op_name + source line, and prints the heaviest ones.  Works on
CPU and GPU (on a shared GPU it uses XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 by default).

  python bench/perf_profile.py --workload discrete --batch 64
  JAX_PLATFORMS=cuda python bench/perf_profile.py --workload cmemory --batch 256 --top 40
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import re
import shutil
import sys
import tempfile

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perf_gate as g  # noqa: E402  (sets JAX_PLATFORMS=cpu unless already set)
import jax  # noqa: E402


def instr_map(hlo_text):
  m = {}
  for line in hlo_text.splitlines():
    mm = re.match(r"\s*(?:ROOT )?%?([\w.\-]+) = ", line)
    if not mm:
      continue
    on = re.search(r'op_name="([^"]*)"', line)
    sf = re.search(r'source_file="([^"]*)"', line)
    sl = re.search(r"source_line=(\d+)", line)
    src = (sf.group(1).split("/")[-1] + ":" + sl.group(1)) if sf and sl else ""
    m[mm.group(1)] = (on.group(1) if on else "", src)
  return m


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--workload", choices=("discrete", "cbandit", "cmemory"), default="discrete")
  ap.add_argument("--batch", type=int, default=None)
  ap.add_argument("--iters", type=int, default=3)
  ap.add_argument("--top", type=int, default=30)
  ap.add_argument("--by", choices=("source", "op"), default="source")
  args = ap.parse_args()

  if args.workload == "discrete":
    fn, (carry, rngs), ntrans = g.build_discrete(batch=args.batch or 64)
    call_args = (carry, rngs)
  else:
    fn, call_args, ntrans = g.build_continuous(args.workload, batch=args.batch or 32)
  jax.block_until_ready(fn(*call_args))
  hlo = fn.lower(*call_args).compile().as_text()
  names = instr_map(hlo)

  tdir = tempfile.mkdtemp(prefix="perf_profile_")
  try:
    with jax.profiler.trace(tdir, create_perfetto_trace=True):
      for _ in range(args.iters):
        jax.block_until_ready(fn(*call_args))
    files = sorted(glob.glob(os.path.join(tdir, "**", "perfetto_trace.json.gz"), recursive=True))
    events = json.load(gzip.open(files[-1]))["traceEvents"]
  finally:
    shutil.rmtree(tdir, ignore_errors=True)

  agg, cnt, total, unmatched = collections.Counter(), collections.Counter(), 0.0, collections.Counter()
  for e in events:
    if e.get("ph") != "X" or "dur" not in e:
      continue
    name = e["name"]
    key = None
    for cand in (name, name.split(":")[0], name.split(" ")[0]):
      if cand in names:
        op, src = names[cand]
        key = (src or op[-70:]) if args.by == "source" else re.sub(r"\.\d+$", "", cand) + " " + op[-50:]
        break
    if key is None:
      unmatched[name] += e["dur"]
      continue
    agg[key] += e["dur"]
    cnt[key] += 1
    total += e["dur"]
  per_iter = total / args.iters / 1e3
  print(f"backend={jax.default_backend()} workload={args.workload} transitions/call={ntrans} "
        f"attributed device/op time per call {per_iter:.1f} ms")
  for k, v in agg.most_common(args.top):
    print(f"{v / args.iters / 1e3:9.2f} ms {100 * v / total:5.1f}%  x{cnt[k] // args.iters:<6d} {k}")
  if unmatched:
    print("(host/runtime wrapper events such as ThunkExecutor and block_until_ready overlap the ops above "
          "and are not attributed)")


if __name__ == "__main__":
  main()
