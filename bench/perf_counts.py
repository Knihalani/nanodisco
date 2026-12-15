"""Timing-free cost metrics for the gate workloads (deterministic, contention-proof).

For each perf_gate workload, compiles the exact jitted program and reports:
  flops/transition   dot/conv FLOPs (incl. inside fusions), trip-count weighted, per transition
  bytes/transition   bytes written by top-level ops (memory-traffic proxy), per transition
  kernels/step       static count of top-level ops (fusions, custom calls, dots,
                     copies...) inside loop bodies, weighted by trip count, per
                     inner step: a proxy for GPU kernel launches (each such op is
                     roughly one launch on GPU), which is what bounds small-batch
                     GPU throughput.
These do not depend on machine load, so several agents can use them at once.
CPU fusion decisions differ from GPU's, so kernels/step is a proxy, not a count.

Usage: python bench/perf_counts.py [--json] [--cpu-rng]

By default threefry is lowered UNROLLED (as on CUDA/ROCm).  JAX's CPU-only
rolled lowering turns every random draw into a 5-trip while loop of ~17 tiny
ops, which inflated kernels/step ~5x on discrete (13.8k, of which ~10.2k were
threefry loop bodies) although on a T4 each draw is ~1 fused kernel.
Values are bitwise identical either way.  --cpu-rng restores the CPU lowering.
Bytes of dynamic-update-slice (scan output stacking) are counted as the
updated slice, not the whole buffer (XLA updates in place).
"""
from __future__ import annotations

import json
import os
import re
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if "--cpu-rng" not in sys.argv:
  from jax._src.random import threefry2x32 as _tf  # noqa: E402
  from jax._src.interpreters import mlir as _mlir  # noqa: E402
  _mlir.register_lowering(_tf.threefry2x32_p, _tf._threefry2x32_lowering_rule, platform="cpu")
import perf_gate as g  # noqa: E402

LAUNCH_OPS = ("fusion", "custom-call", "dot", "convolution", "copy", "transpose", "scatter",
              "gather", "dynamic-update-slice", "dynamic-slice", "sort", "reduce", "concatenate",
              "broadcast", "rng", "select-and-scatter", "all-reduce", "pad", "slice", "add", "multiply",
              "subtract", "divide", "exponential", "log", "tanh", "maximum", "minimum", "select",
              "compare", "convert", "negate", "iota", "reshape", "bitcast-convert", "xor", "and", "or",
              "shift-left", "shift-right-logical", "power", "sqrt", "rsqrt", "logistic", "clamp",
              "abs", "sign", "floor", "remainder", "exponential-minus-one", "log-plus-one", "not")
NO_LAUNCH = ("parameter", "constant", "get-tuple-element", "tuple", "bitcast", "after-all",
             "partition-id", "replica-id")
DTYPE_BYTES = {"f32": 4, "s32": 4, "u32": 4, "f16": 2, "bf16": 2, "pred": 1, "s8": 1, "u8": 1,
               "f64": 8, "s64": 8, "u64": 8, "s16": 2, "u16": 2}


def _split_instr(line):
  """'%name = TYPE opcode(args), attrs' -> (name, type_str, opcode, rest) or None."""
  m = re.match(r"\s*(?:ROOT )?%([\w.\-]+) = ", line)
  if not m:
    return None
  i = m.end()
  if line[i] == "(":
    depth = 0
    for j in range(i, len(line)):
      depth += line[j] == "("
      depth -= line[j] == ")"
      if depth == 0:
        break
    typ, i = line[m.end():j + 1], j + 2
  else:
    j = line.index(" ", i)
    typ, i = line[i:j], j + 1
  m2 = re.match(r"([\w\-]+)\(", line[i:])
  if not m2:
    return None
  return m.group(1), typ, m2.group(1), line[i + m2.end():]


def _shape_dims(typ):
  m = re.match(r"(\w+)\[([\d,]*)\]", typ)
  if not m:
    return None, []
  return m.group(1), [int(x) for x in m.group(2).split(",") if x]


def _nbytes(typ):
  tot = 0
  for dt, dims in re.findall(r"(\w+)\[([\d,]*)\]", typ):
    n = 1
    for x in dims.split(","):
      if x:
        n *= int(x)
    tot += n * DTYPE_BYTES.get(dt, 4)
  return tot


def _computations(txt):
  comps, cur, name, entry = {}, [], None, None
  for line in txt.splitlines():
    if not line.startswith(" ") and line.rstrip().endswith("{") and ("%" in line or line.startswith("ENTRY")):
      m = re.match(r"^(?:ENTRY )?%?([\w.\-]+)", line)
      name, cur = m.group(1), []
      if line.startswith("ENTRY"):
        entry = name
      continue
    if line.startswith("}"):
      if name:
        comps[name] = cur
      name = None
      continue
    if name:
      cur.append(line)
  return comps, entry


def analyze(txt):
  """Trip-count-weighted (launches, dot_flops, bytes_written) from ENTRY."""
  comps, entry = _computations(txt)
  shapes = {}
  parsed = {}
  for c, lines in comps.items():
    pl = []
    for line in lines:
      r = _split_instr(line)
      if r:
        shapes[r[0]] = r[1]
        pl.append(r)
    parsed[c] = pl
  memo, fmemo = {}, {}

  def dot_flops(typ, rest):
    _, out = _shape_dims(typ)
    ops = re.findall(r"%([\w.\-]+)", rest.split(")")[0])
    lc = re.search(r"lhs_contracting_dims=\{([\d,]*)\}", rest)
    if not ops or not lc:
      return 0
    _, ld = _shape_dims(shapes.get(ops[0], ""))
    k = 1
    for d in lc.group(1).split(","):
      if d and int(d) < len(ld):
        k *= ld[int(d)]
    n = 1
    for x in out:
      n *= x
    return 2 * n * k

  def inner_flops(cname):  # flops of dots inside a fused / called computation
    if cname in fmemo:
      return fmemo[cname]
    f = 0
    for name, typ, op, rest in parsed.get(cname, []):
      if op in ("dot", "convolution"):
        f += dot_flops(typ, rest)
      for sub in re.findall(r"(?:calls|to_apply)=%?([\w.\-]+)", rest):
        f += inner_flops(sub)
    fmemo[cname] = f
    return f

  def _root_dus(fname):
    for line in comps.get(fname, []):
      if line.strip().startswith("ROOT"):
        r = _split_instr(line)
        return r if r and r[2] == "dynamic-update-slice" else None
    return None

  def _is_dus(op, rest):
    if op == "dynamic-update-slice":
      return True
    m = re.search(r"calls=%?([\w.\-]+)", rest) if op == "fusion" else None
    return bool(m and _root_dus(m.group(1)))

  def _dus_update_bytes(op, rest, cname):
    if op == "fusion":
      rest = _root_dus(re.search(r"calls=%?([\w.\-]+)", rest).group(1))[3]
    ops = re.findall(r"%([\w.\-]+)", rest.split(")")[0])
    return _nbytes(shapes.get(ops[1], ""))

  def walk(cname):
    if cname in memo:
      return memo[cname]
    L = F = B = 0.0
    for name, typ, op, rest in parsed.get(cname, []):
      if op == "while":
        body = re.search(r"body=%?([\w.\-]+)", rest).group(1)
        cond = re.search(r"condition=%?([\w.\-]+)", rest).group(1)
        trip = re.search(r'"known_trip_count":\{"n":"(\d+)"', rest)
        n = int(trip.group(1)) if trip else 1
        for sub in (body, cond):
          l, f, b = walk(sub)
          L, F, B = L + n * l, F + n * f, B + n * b
      elif op == "conditional":
        brs = re.findall(r"%([\w.\-]+)", rest.split("branch_computations=")[-1].split("}")[0]) \
            if "branch_computations" in rest else \
            [re.search(r"true_computation=%?([\w.\-]+)", rest).group(1),
             re.search(r"false_computation=%?([\w.\-]+)", rest).group(1)]
        res = [walk(x) for x in brs]
        l, f, b = max(res)
        L, F, B = L + 1 + l, F + f, B + b
      elif op == "call":
        l, f, b = walk(re.search(r"to_apply=%?([\w.\-]+)", rest).group(1))
        L, F, B = L + l, F + f, B + b
      elif op in NO_LAUNCH:
        continue
      else:
        L += 1
        B += _dus_update_bytes(op, rest, cname) if _is_dus(op, rest) else _nbytes(typ)
        if op in ("dot", "convolution"):
          F += dot_flops(typ, rest)
        for sub in re.findall(r"calls=%?([\w.\-]+)", rest):
          F += inner_flops(sub)
    memo[cname] = (L, F, B)
    return memo[cname]

  return walk(entry)


def metrics(fn, args, ntrans, inner_steps):
  txt = fn.lower(*args).compile().as_text()
  launches, flops, nbytes = analyze(txt)
  return {"flops_per_transition": flops / ntrans,
          "bytes_per_transition": nbytes / ntrans,
          "kernels_per_step": launches / inner_steps}


def main():
  out = {}
  fn, args, n = g.build_discrete()
  out["discrete"] = metrics(fn, args, n, 4)
  rp = g.load_cont_rule()
  for kind in ("cbandit", "cmemory"):
    fn, args, n = g.build_continuous(kind, rp=rp)
    out[f"cont_{kind}"] = metrics(fn, args, n, 6)
  if "--json" in sys.argv:
    print(json.dumps(out))
  else:
    for k, v in out.items():
      print(f"{k:14s} flops/trans {v['flops_per_transition'] / 1e6:8.3f}M  bytes/trans {v['bytes_per_transition'] / 1e3:8.1f}KB"
            f"  kernels/step {v['kernels_per_step']:8.0f}")


if __name__ == "__main__":
  main()
