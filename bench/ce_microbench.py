"""Isolate the R30 CE planner (rule_episodic._ce_plan) at the shapes groups-CMA discovery runs it.

  python bench/ce_microbench.py [--groups base16,fewact,hidim] [--pop 24] [--scen 6] [--batch 24]
                                [--windows 6] [--reps 3] [--variants off,disc,lead_only,deploy,fast_disc,fast_deploy,
                                                            bits_disc,bits_lead_only,bits_deploy]
                                [--hlo 1] [--dump DIR] [--compare 1] [--out reports/ce_microbench.jsonl]

Real call nesting (blackbox_groups.cma_refine_groups -> make_group_fitness -> popfitness):
  jit( vmap_pop( vmap_scen( one_fitness ) ) ), one_fitness = meta_train.scan_online_inner_updates_adam_curve:
    lax.scan over inner_steps (150) windows, carry (p, opt_state, env_state, obs, h, rule memory incl. ce_*):
      rollout lax.scan over T = horizon steps; _rollout_then_grad -> rule_episodic.apply_rule -> _ce_plan
        (_ce_plan: leader-clustering lax.scan over T, scatter-adds into ce_n/ce_rs/ce_nr, value-iteration
         lax.scan over CE_SWEEPS);  Adam update;  lax.cond(step % 5 == 0 | last, validation_fn, nan)(p).
  Per call B = batch (24); lanes per group program = pop * scen * batch (24*6*24 = 3456 at discovery);
  the center/elite guard is the same program at pop 2.  One program per group, groups run per generation.

This bench mirrors that nesting: jit(vmap_pop(vmap_scen(lax.scan over W windows))) carrying the CE memory
dict (plus a small stand-in agent carry read by a lax.cond every 5th window), with per-window inputs built
from per-lane random MDP trajectories through the group's real agent key function (agent.keys, key_mode 3),
so descriptors cluster like they do in discovery.  Variants set the module constants _ce_plan reads at
trace time (CE_FAST, CE_WARM, CE_SWEEPS, ... and the ND_CE_FAST_LEAD/VI env vars); "off" runs the same
window body without the planner (key generation and a reduction only) = the CE-off-equivalent work.

Variant spec: name or name:K=V,K=V where K sets rule_episodic.CE_<K> (typed like the current value) when
that attribute exists, and always the env var ND_CE_<K> (so trace-time env flags like FAST_LEAD work).
Built-ins: off | disc (discovery: WARM=1 SWEEPS=2) | lead_only (disc with SWEEPS=0: clustering+scatter
only) | deploy (WARM=0 SWEEPS=20) | fast_disc | fast_deploy (same with FAST=1) | bits_disc | bits_lead_only |
bits_deploy (same with LEAD_BITS=1: rule_episodic._ce_lead_bits, the bitmask leader clustering) |
bitsfast_disc | bitsfast_deploy (LEAD_BITS=1 with FAST=1: bitmask leader + FAST's folded VI normalisation) |
stats_disc | stats_disc_scan | stats_deploy | fast_stats_disc | fast_stats_deploy (ND_CE_STATS=1 forms) | carry_disc | carry_deploy
(same with CARRY=1: in-place centroid write in the lead scan, values bitwise identical).

--aot-gpu bench/t4_target_config.txtpb compiles every variant deviceless for that GPU (Tesla T4 config)
and reports the GPU compiled-HLO anatomy instead of CPU timings; it needs the jax_cuda12_plugin and
jax_cuda12_pjrt wheels matching jax on PYTHONPATH (no GPU, run with JAX_PLATFORMS=cpu).

Outputs per (group, variant): s/window (median of reps, W windows per call, compile excluded), and with
--hlo 1 the compiled-HLO anatomy: every while loop (trip count, nesting, carried leaf shapes, kernels per
body = non-trivial top-level instructions: fusions, copies, scatters, dots, custom-calls, ...), copies
of big buffers, scatters (and whether a same-shape copy sits next to them), kernels and bytes touched per
window (sum of operand+result bytes of executed kernels; on CPU this is the CPU fusion graph, rerun on
the GPU for the real one).  --compare 1 checks variants against the default planner with the same
WARM/SWEEPS over the chained windows: max |diff| of qt and of every memory leaf, and whether the integer
count tables (ce_n, ce_nr) and ce_used match exactly (they are functions of the cluster ids cids).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402

BUILTIN = {
    "off": None,
    "disc": {"FAST": "0", "WARM": "1", "SWEEPS": "2"},
    "lead_only": {"FAST": "0", "WARM": "1", "SWEEPS": "0"},
    "deploy": {"FAST": "0", "WARM": "0", "SWEEPS": "20"},
    "fast_disc": {"FAST": "1", "WARM": "1", "SWEEPS": "2"},
    "fast_deploy": {"FAST": "1", "WARM": "0", "SWEEPS": "20"},
    "bits_disc": {"FAST": "0", "LEAD_BITS": "1", "WARM": "1", "SWEEPS": "2"},
    "bits_lead_only": {"FAST": "0", "LEAD_BITS": "1", "WARM": "1", "SWEEPS": "0"},
    "bits_deploy": {"FAST": "0", "LEAD_BITS": "1", "WARM": "0", "SWEEPS": "20"},
    "bitsfast_disc": {"FAST": "1", "LEAD_BITS": "1", "WARM": "1", "SWEEPS": "2"},
    "bitsfast_deploy": {"FAST": "1", "LEAD_BITS": "1", "WARM": "0", "SWEEPS": "20"},
    # ND_CE_STATS=1: carried row totals + folded normalisation + unrolled sweeps (STATS_UNROLL=0: scan)
    "stats_disc": {"FAST": "0", "WARM": "1", "SWEEPS": "2", "STATS": "1"},
    "stats_disc_scan": {"FAST": "0", "WARM": "1", "SWEEPS": "2", "STATS": "1", "STATS_UNROLL": "0"},
    "stats_deploy": {"FAST": "0", "WARM": "0", "SWEEPS": "20", "STATS": "1"},
    "fast_stats_disc": {"FAST": "1", "WARM": "1", "SWEEPS": "2", "STATS": "1"},
    "fast_stats_deploy": {"FAST": "1", "WARM": "0", "SWEEPS": "20", "STATS": "1"},
    # combined: bitmask leader + bandwidth-form statistics/VI
    "bitsstats_disc": {"FAST": "0", "LEAD_BITS": "1", "STATS": "1", "WARM": "1", "SWEEPS": "2"},
    "bitsstats_deploy": {"FAST": "0", "LEAD_BITS": "1", "STATS": "1", "WARM": "0", "SWEEPS": "20"},
    "carry_disc": {"FAST": "0", "WARM": "1", "SWEEPS": "2", "CARRY": "1"},
    "carry_deploy": {"FAST": "0", "WARM": "0", "SWEEPS": "20", "CARRY": "1"},
}


def parse_variant(spec):
  name, _, kv = spec.partition(":")
  if not kv:
    if name not in BUILTIN:
      raise ValueError(f"unknown variant {name!r}")
    return name, BUILTIN[name]
  base = dict(BUILTIN.get(name) or {})
  for item in kv.split(","):
    k, v = item.split("=")
    base[k.strip().upper()] = v.strip()
  return name, base


class Flags:
  """Set CE module constants / env vars for one variant; restore afterwards."""

  def __init__(self, re_mod, flags):
    self.re, self.flags = re_mod, flags or {}

  def __enter__(self):
    self.saved_attr, self.saved_env = {}, {}
    for k, v in self.flags.items():
      attr = "CE_" + k
      if hasattr(self.re, attr):
        cur = getattr(self.re, attr)
        self.saved_attr[attr] = cur
        typ = type(cur)
        setattr(self.re, attr, (v == "1") if typ is bool else typ(v))
      env = "ND_CE_" + k
      self.saved_env[env] = os.environ.get(env)
      os.environ[env] = v
    return self

  def __exit__(self, *a):
    for k, v in self.saved_attr.items():
      setattr(self.re, k, v)
    for k, v in self.saved_env.items():
      if v is None:
        os.environ.pop(k, None)
      else:
        os.environ[k] = v


# ----------------------------------------------------------------------------- inputs

def make_inputs(g, pop, scen, batch, windows, seed=0):
  """Per-lane random-MDP trajectories: state ids, actions, rewards, terminals, (pop,scen,W,T,B)."""
  from nanodisco import mdps
  S, A, H = g["num_states"], g["num_actions"], g["horizon"]
  D = g.get("obs_dim", 16)
  rng = np.random.default_rng(seed)
  embed = np.stack([mdps.make_embed(np.random.default_rng(seed + 11 * i), batch, S, D, g.get("embed_mode", "unit"))
                    for i in range(scen)]).astype(np.float32)  # (scen,B,S,D), shared by the population
  trans = rng.integers(0, S, size=(scen, batch, S, A))
  trans[..., 0] = np.stack([np.stack([rng.permutation(S) for _ in range(batch)]) for _ in range(scen)])
  rtab = (rng.random((scen, batch, S, A)) < 0.25) * rng.normal(size=(scen, batch, S, A))
  T = H
  st = np.zeros((pop, scen, windows, T, batch), np.int32)
  ac = rng.integers(0, A, size=(pop, scen, windows, T, batch)).astype(np.int32)
  rw = np.zeros((pop, scen, windows, T, batch), np.float32)
  si, bi = np.arange(scen)[None, :, None], np.arange(batch)[None, None, :]
  for w in range(windows):
    s = rng.integers(0, S, size=(pop, scen, batch))  # episode start (one episode per window, T = horizon)
    for t in range(T):
      st[:, :, w, t] = s
      a = ac[:, :, w, t]
      rw[:, :, w, t] = rtab[si, bi, s, a] + 0.02 * rng.normal(size=s.shape)
      s = trans[si, bi, s, a]
  term = np.zeros((pop, scen, windows, T, batch), bool)
  term[:, :, :, -1] = True
  return embed, st, ac, rw, term


# ----------------------------------------------------------------------------- program

def build(re_mod, g, ap, ce_on, pop, scen, batch, windows, cond=True, return_q=False):
  import jax
  import jax.numpy as jnp
  from nanodisco import agent as compact_agent
  A, H = g["num_actions"], g["horizon"]
  T = H
  kd = int(ap["key_obs"]["w"].shape[-1])
  F = A * kd
  phase = (jnp.arange(T, dtype=jnp.float32) / max(1, H - 1))

  def lane(embed, st, ac, rw, term):
    # embed (B,S,D); st/ac/rw/term (W,T,B): one (member, scenario) of the real program
    mem0 = re_mod._ce_initial_memory(batch, A, F) if ce_on else {}
    vp0 = jnp.zeros((64,), jnp.float32)  # stand-in for the agent params the validation cond reads

    def body(carry, xs):
      mem, vp = carry
      s, a, r, tm, idx = xs
      obs = embed[jnp.arange(batch)[None], s]  # (T,B,D)
      obs = jnp.concatenate([obs, jnp.broadcast_to(phase[:, None, None], obs.shape[:2] + (1,))], -1)
      ko = compact_agent.keys(ap, None, obs, A)
      pi = jnp.mean(ko["key"], -1)  # (T,B,A) stand-in for the rest of the rule's target
      if ce_on:
        qt, cm = re_mod._ce_plan({}, mem, {"key": ko["key"], "state_key": ko["state_key"]}, a, r, tm)
        mem = dict(mem) | cm
        pi = pi + re_mod.CE_ALPHA * qt
      vp = 0.99 * vp + 0.01 * jnp.mean(pi)
      if cond:
        val = jax.lax.cond((idx % 5 == 0) | (idx == windows - 1), lambda p: jnp.sum(jnp.tanh(p)),
                           lambda p: jnp.float32(jnp.nan), vp)
      else:
        val = jnp.sum(vp)
      out = (val, qt) if (return_q and ce_on) else (val, jnp.sum(pi))
      return (mem, vp), out
    (mem, vp), ys = jax.lax.scan(body, (mem0, vp0), (st, ac, rw, term, jnp.arange(windows)))
    return mem, ys

  def program(embed, st, ac, rw, term):
    per_member = lambda s, a, r, t: jax.vmap(lane)(embed, s, a, r, t)  # vmap scen
    return jax.vmap(per_member)(st, ac, rw, term)  # vmap pop
  return jax.jit(program)


# ----------------------------------------------------------------------------- HLO anatomy

_DT = {"pred": 1, "s8": 1, "u8": 1, "s16": 2, "u16": 2, "f16": 2, "bf16": 2, "s32": 4, "u32": 4, "f32": 4,
       "s64": 8, "u64": 8, "f64": 8, "c64": 8, "c128": 16}
_SHAPE = re.compile(r"\b(pred|s8|u8|s16|u16|f16|bf16|s32|u32|f32|s64|u64|f64|c64|c128)\[([\d,]*)\]")
_FREE = {"parameter", "constant", "get-tuple-element", "tuple", "bitcast", "while", "conditional", "call",
         "after-all", "opt-barrier", "partition-id", "replica-id", "add-dependency", "domain"}


def _shapes(s):
  out = []
  for dt, dims in _SHAPE.findall(s):
    d = tuple(int(x) for x in dims.split(",") if x)
    out.append((dt, d))
  return out


def _nbytes(shapes):
  return sum(_DT[dt] * int(np.prod(d)) for dt, d in shapes)


def _balanced(s, i):
  """s[i] == '(' -> index after the matching ')'."""
  depth = 0
  for j in range(i, len(s)):
    if s[j] == "(":
      depth += 1
    elif s[j] == ")":
      depth -= 1
      if depth == 0:
        return j + 1
  return len(s)


def parse_hlo(text):
  comps, entry, cur = {}, None, None
  for line in text.splitlines():
    st = line.strip()
    if not st or st.startswith("//") or st.startswith("HloModule"):
      continue
    if cur is None:
      m = re.match(r"^(ENTRY\s+)?%?([\w.\-]+)\s*(\(|\{)", st)
      if m and st.endswith("{"):
        cur = m.group(2)
        comps[cur] = []
        if m.group(1):
          entry = cur
      continue
    if st == "}":
      cur = None
      continue
    m = re.match(r"^(ROOT\s+)?%?([\w.\-]+)\s*=\s*", st)
    if not m:
      continue
    rest = st[m.end():]
    if rest.startswith("("):
      k = _balanced(rest, 0)
      shape_s, rest = rest[:k], rest[k:].lstrip()
    else:
      shape_s, _, rest = rest.partition(" ")
    mo = re.match(r"([\w\-]+)\(", rest)
    if not mo:
      continue
    op = mo.group(1)
    k = _balanced(rest, mo.end() - 1)
    operands, attrs = rest[mo.end():k - 1], rest[k:]
    ins = {"name": m.group(2), "op": op, "shape": shape_s, "operands": operands, "attrs": attrs,
           "out_shapes": _shapes(shape_s), "in_shapes": _shapes(operands)}
    for key in ("body", "condition", "calls", "to_apply", "true_computation", "false_computation"):
      mm = re.search(rf"\b{key}=%?([\w.\-]+)", attrs)
      if mm:
        ins[key] = mm.group(1)
    mm = re.search(r"branch_computations=\{([^}]*)\}", attrs)
    if mm:
      ins["branches"] = [x.strip().lstrip("%") for x in mm.group(1).split(",")]
    mm = re.search(r'"known_trip_count"\s*:\s*\{\s*"n"\s*:\s*"(\d+)"', attrs)
    ins["trip"] = int(mm.group(1)) if mm else None
    comps[cur].append(ins)
  for instrs in comps.values():  # operands are printed by name only: resolve their shapes
    by_name = {i["name"]: i["out_shapes"] for i in instrs}
    for i in instrs:
      if not i["in_shapes"]:
        i["in_shapes"] = [sh for nm in re.findall(r"%([\w.\-]+)", i["operands"]) for sh in by_name.get(nm, [])]
  return comps, entry


def _contains(comps, cname, op, seen=None):
  seen = seen or set()
  if cname in seen or cname not in comps:
    return False
  seen.add(cname)
  for ins in comps[cname]:
    if ins["op"] == op:
      return True
    for key in ("calls", "to_apply"):
      if key in ins and _contains(comps, ins[key], op, seen):
        return True
  return False


def anatomy(text, windows, big_bytes):
  """Walk the executed (non-fused) computations from ENTRY with execution multiplicities."""
  comps, entry = parse_hlo(text)
  loops, copies, scatters = [], [], []
  tot = defaultdict(float)  # kernels / bytes executed, split by depth bucket

  def walk(cname, mult, depth, path, branch_frac=1.0):
    nk, nb = 0, 0
    for ins in comps.get(cname, []):
      op = ins["op"]
      if op == "while":
        trip = ins["trip"]
        carry = [(dt, d) for dt, d in ins["out_shapes"]]
        big = sorted({f"{dt}{list(d)}" for dt, d in carry if _DT[dt] * int(np.prod(d)) >= big_bytes})
        lp = {"name": ins["name"], "trip": trip, "depth": depth + 1, "path": path + [ins["name"]],
              "carry_leaves": len(carry), "carry_bytes": _nbytes(carry), "big_carry": big,
              "has_s32_vec": any(dt == "s32" and len(d) >= 1 and int(np.prod(d)) > 1 for dt, d in carry)}
        t = trip if trip is not None else 1
        bk, bb = walk(ins["body"], mult * t, depth + 1, lp["path"])
        ck, cb = walk(ins["condition"], mult * (t + 1), depth + 1, lp["path"] + ["cond"])
        lp.update(body_kernels=bk, body_bytes=bb, cond_kernels=ck, exec_mult=mult)
        loops.append(lp)
        continue
      if op == "conditional":
        brs = ins.get("branches") or [ins.get("true_computation"), ins.get("false_computation")]
        for b in brs:
          if b:
            walk(b, mult, depth, path + [ins["name"] + ":" + b], branch_frac=1.0)
        continue
      if op == "call":
        sub = ins.get("to_apply") or ins.get("calls")
        if sub:
          k, b = walk(sub, mult, depth, path)
          nk += k; nb += b
        continue
      if op in _FREE:
        continue
      byts = _kernel_bytes(comps, ins)
      nk += 1
      nb += byts
      tot["kernels"] += mult
      tot["bytes"] += mult * byts
      tot[f"kernels_d{depth}"] += mult
      tot[f"bytes_d{depth}"] += mult * byts
      outb = _nbytes(ins["out_shapes"])
      if op in ("copy", "copy-start") or (op == "fusion" and ins.get("calls") and _only_copy(comps, ins["calls"])):
        if outb >= big_bytes:
          copies.append({"op": op, "name": ins["name"], "shape": ins["shape"], "bytes": outb, "mult": mult,
                         "path": "/".join(path), "per_window": mult / windows})
      is_sc = op == "scatter" or (op == "fusion" and ins.get("calls") and _contains(comps, ins["calls"], "scatter"))
      if is_sc:
        same_copy = any(o["op"] in ("copy", "copy-start") and o["shape"] == ins["shape"] for o in comps[cname])
        in_place_hint = "output_to_operand_aliasing" in ins["attrs"] or op == "scatter"
        scatters.append({"op": op, "name": ins["name"], "shape": ins["shape"], "bytes": outb, "mult": mult,
                         "path": "/".join(path), "copy_same_shape_in_comp": same_copy,
                         "attrs_alias": "output_to_operand_aliasing" in ins["attrs"], "in_place_hint": in_place_hint})
    return nk, nb

  walk(entry, 1.0, 0, [])
  return {"loops": loops, "copies": copies, "scatters": scatters, "totals": dict(tot),
          "n_while": sum(1 for c in comps.values() for i in c if i["op"] == "while"),
          "n_conditional": sum(1 for c in comps.values() for i in c if i["op"] == "conditional")}


def _kernel_bytes(comps, ins):
  """Bytes a kernel moves: result + operands, except that dynamic-slice reads only the slice and
  dynamic-update-slice / scatter (in place when the result has an operand's shape) touch only the update."""
  op, out = ins["op"], ins["out_shapes"]
  sub = ins.get("calls") if op == "fusion" else None
  has = lambda o: op == o or (sub is not None and _contains(comps, sub, o))
  outb = _nbytes(out)
  ins_b = [_nbytes([sh]) for sh in ins["in_shapes"]]
  if has("dynamic-update-slice") or has("scatter"):
    if len(out) == 1 and out[0] in ins["in_shapes"]:  # in place: drop the aliased buffer, touch the update twice
      rest = list(ins["in_shapes"]); rest.remove(out[0])
      return 2 * _nbytes(rest)
  if has("dynamic-slice"):
    return outb + sum(min(b, outb) for b in ins_b)
  return outb + sum(ins_b)


def _only_copy(comps, cname):
  ops = [i["op"] for i in comps.get(cname, []) if i["op"] not in ("parameter",)]
  return bool(ops) and all(o in ("copy", "bitcast", "transpose") for o in ops)


def label_loops(loops, W, T, sweeps):
  for lp in loops:
    if lp["depth"] == 1 and lp["trip"] == W:
      lp["label"] = "window(scan over inner steps)"
    elif lp["depth"] >= 2 and lp["trip"] == T and lp["has_s32_vec"]:
      lp["label"] = "ce_lead(leader clustering scan)"
    elif lp["depth"] >= 2 and lp["trip"] == sweeps:
      lp["label"] = "ce_sweep(value iteration)"
    else:
      lp["label"] = "other"
  return loops


# ----------------------------------------------------------------------------- main

def main():
  ap_ = argparse.ArgumentParser()
  ap_.add_argument("--groups", default="base16,fewact,hidim")
  ap_.add_argument("--pop", type=int, default=24)
  ap_.add_argument("--scen", type=int, default=6)
  ap_.add_argument("--batch", type=int, default=24)
  ap_.add_argument("--windows", type=int, default=6, help="chained windows per call (inner steps)")
  ap_.add_argument("--reps", type=int, default=3)
  ap_.add_argument("--variants", default="off,disc,lead_only,deploy,fast_disc,fast_deploy,bits_disc,bits_lead_only,bits_deploy")
  ap_.add_argument("--cond", type=int, default=1, help="lax.cond every 5th window like the validation cond")
  ap_.add_argument("--hlo", type=int, default=1)
  ap_.add_argument("--dump", default="", help="directory for compiled HLO text per (group, variant)")
  ap_.add_argument("--compare", type=int, default=1, help="max|diff| of variants vs the default planner")
  ap_.add_argument("--compare-pop", type=int, default=4, help="pop used for --compare (smaller is fine)")
  ap_.add_argument("--bw-gbs", type=float, default=300.0, help="device bandwidth for est_ms_per_window (T4 ~300)")
  ap_.add_argument("--launch-us", type=float, default=5.0, help="per-kernel launch cost for est_ms_per_window")
  ap_.add_argument("--out", default="reports/ce_microbench.jsonl")
  ap_.add_argument("--aot-gpu", default="",
                  help="GpuTargetConfigProto text file (e.g. bench/t4_target_config.txtpb): compile deviceless for that "
                       "GPU and report its HLO anatomy instead of running (needs the jax_cuda12 plugin importable; "
                       "no GPU needed; --compare is skipped)")
  a = ap_.parse_args()

  import jax
  import jax.numpy as jnp
  from nanodisco import rule_episodic as re_mod
  from nanodisco.envgroups import GROUP_CONFIGS, HIGHDIM_GROUPS, init_agent_for_group
  if re_mod.CE_DESC != "key" or re_mod.CE_H != 0:
    raise SystemExit("bench covers the discovery config: ND_CE_DESC=key, ND_CE_H=0")
  re_mod.KEY_EMA = True; re_mod.ITER_READS = 1; re_mod.CONTRAST_DIR = True  # as gpu_width.py (no CE effect)
  G = {g["name"]: g for g in list(GROUP_CONFIGS) + list(HIGHDIM_GROUPS)}
  dev = str(jax.devices()[0])
  aot_sh, aot_dev = None, None
  if a.aot_gpu:
    from jax.experimental import topologies
    topo = topologies.get_topology_desc(platform="cuda", topology_name="", topology="1x1x1",
                                        target_config=open(a.aot_gpu).read())
    aot_sh = jax.sharding.SingleDeviceSharding(topo.devices[0])
    aot_dev = "aot:" + str(topo.devices[0].device_kind)
    a.compare = 0
  print("device", dev, "jax", jax.__version__, "CE_SLOTS", re_mod.CE_SLOTS, "CE_THETA", re_mod.CE_THETA,
        "CE_ALPHA", re_mod.CE_ALPHA, flush=True)
  variants = [parse_variant(v) for v in a.variants.split(",") if v]
  W = a.windows
  if a.dump:
    os.makedirs(a.dump, exist_ok=True)
  if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

  for gname in a.groups.split(","):
    g = G[gname]
    agent_p = init_agent_for_group(g, seed=100, hidden=64, obs_dim=17)
    A, T = g["num_actions"], g["horizon"]
    kd = int(agent_p["key_obs"]["w"].shape[-1])
    F, C = A * kd, re_mod.CE_SLOTS
    lanes = a.pop * a.scen * a.batch
    per_lane = {"ce_cent": C * F * 4, "ce_used": 4, "ce_kmean": F * 4, "ce_n": C * A * C * 4, "ce_rs": C * A * 4,
                "ce_nr": C * A * 4, "ce_t": 4, "ce_v(warm)": C * 4}
    shapes = {"T": T, "B": a.batch, "A": A, "key_dim": kd, "F": F, "C": C, "pop": a.pop, "scen": a.scen,
              "lanes": lanes, "ce_n_shape_per_call": [a.batch, C, A, C],
              "ce_n_program_shape": [a.pop, a.scen, a.batch, C, A, C],
              "ce_bytes_per_lane": per_lane, "ce_bytes_per_lane_total_warm": sum(per_lane.values()),
              "ce_bytes_program_MB": round(sum(per_lane.values()) * lanes / 2 ** 20, 1)}
    print("SHAPES", gname, json.dumps(shapes), flush=True)
    inputs = make_inputs(g, a.pop, a.scen, a.batch, W, seed=1)
    dev_in = [jnp.asarray(x) for x in inputs]
    big = int(0.25 * C * A * C * 4 * lanes)  # flags copies >= 1/4 of the program's ce_n buffer

    for vname, flags in variants:
      ce_on = flags is not None
      with Flags(re_mod, flags):
        sweeps = re_mod.CE_SWEEPS
        fn = build(re_mod, g, agent_p, ce_on, a.pop, a.scen, a.batch, W, cond=bool(a.cond))
        t0 = time.time()
        if aot_sh is not None:  # deviceless GPU compile: HLO anatomy only, nothing runs
          lowered = fn.trace(*[jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=aot_sh) for x in dev_in]).lower(
              lowering_platforms=("cuda",))
        else:
          lowered = fn.lower(*dev_in)
        comp = lowered.compile()
        t_compile = time.time() - t0
        ts = []
        if aot_sh is None:
          out = comp(*dev_in); jax.block_until_ready(out)
          for _ in range(a.reps):
            t0 = time.time(); out = comp(*dev_in); jax.block_until_ready(out); ts.append(time.time() - t0)
        else:
          out = None
        rec = {"device": aot_dev or dev, "group": gname, "variant": vname, "flags": flags, "windows": W, "shapes": shapes,
               "compile_s": round(t_compile, 2), "s_per_call": [round(x, 4) for x in ts],
               "ms_per_window": round(1e3 * statistics.median(ts) / W, 3) if ts else None}
        if a.hlo:
          txt = comp.as_text()
          if a.dump:
            with open(os.path.join(a.dump, f"{gname}_{vname}.hlo.txt"), "w") as f:
              f.write(txt)
          an = anatomy(txt, W, big)
          loops = label_loops(an["loops"], W, T, sweeps)
          tt = an["totals"]
          for lp in loops:
            if lp["trip"] is None:
              lp["trip"] = 1
          rec["hlo"] = {
              "n_while": an["n_while"], "n_conditional": an["n_conditional"],
              "loops": [{k: lp[k] for k in ("label", "trip", "depth", "body_kernels", "cond_kernels", "carry_leaves",
                                             "carry_bytes", "big_carry")} |
                        {"kernels_per_window": round(lp["body_kernels"] * lp["trip"] * lp["exec_mult"] / W, 1),
                         "MB_per_window": round(lp["body_bytes"] * lp["trip"] * lp["exec_mult"] / W / 2 ** 20, 1)}
                        for lp in loops],
              "kernels_per_window": round((tt.get("kernels", 0) - tt.get("kernels_d0", 0)) / W, 1),
              "MB_touched_per_window": round((tt.get("bytes", 0) - tt.get("bytes_d0", 0)) / W / 2 ** 20, 1),
              # crude device model: every kernel pays a launch, every byte moves once at --bw-gbs
              "est_ms_per_window": round(((tt.get("kernels", 0) - tt.get("kernels_d0", 0)) * a.launch_us * 1e-3
                                          + (tt.get("bytes", 0) - tt.get("bytes_d0", 0)) / (a.bw_gbs * 1e9) * 1e3) / W, 3),
              "big_copies": [{k: c[k] for k in ("op", "shape", "bytes", "per_window", "path")} for c in an["copies"]],
              "scatters": [{k: s[k] for k in ("op", "shape", "bytes", "mult", "copy_same_shape_in_comp", "attrs_alias")}
                           for s in an["scatters"]]}
          for lp in loops:
            print(f"  loop {lp['label']:<34} trip={lp['trip']} depth={lp['depth']} body_kernels={lp['body_kernels']} "
                  f"MB/window={lp['body_bytes'] * lp['trip'] * lp['exec_mult'] / W / 2 ** 20:.1f} "
                  f"carry={lp['carry_leaves']} leaves {lp['carry_bytes'] / 2 ** 20:.1f}MB big={lp['big_carry']}", flush=True)
        print("CE", json.dumps({k: v for k, v in rec.items() if k not in ("shapes",)}), flush=True)
        if a.out:
          with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        del out, comp, lowered

    if a.compare:
      cmp_pop = min(a.compare_pop, a.pop)
      cin = [jnp.asarray(x[:cmp_pop]) if i else jnp.asarray(x) for i, x in enumerate(inputs)]
      refs = {}
      for vname, flags in variants:
        if flags is None:
          continue
        ref_flags = {k: v for k, v in flags.items() if k in ("WARM", "SWEEPS")}
        ref_flags.update(FAST="0", LEAD_BITS="0")
        key = tuple(sorted(ref_flags.items()))
        if key not in refs:
          with Flags(re_mod, ref_flags):
            refs[key] = jax.device_get(build(re_mod, g, agent_p, True, cmp_pop, a.scen, a.batch, W, return_q=True)(*cin))
        if flags.get("FAST", "0") != "1" and set(flags) <= {"FAST", "WARM", "SWEEPS"}:
          continue  # the default planner itself
        with Flags(re_mod, flags):
          got = jax.device_get(build(re_mod, g, agent_p, True, cmp_pop, a.scen, a.batch, W, return_q=True)(*cin))
        (rm, (_, rq)), (gm, (_, gq)) = refs[key], got
        res = {"group": gname, "variant": vname, "vs": dict(ref_flags), "pop": cmp_pop, "windows": W,
               "qt_maxabs": float(np.nanmax(np.abs(np.asarray(gq) - np.asarray(rq)))),
               "mem_maxabs": {k: float(np.max(np.abs(np.asarray(gm[k], np.float64) - np.asarray(rm[k], np.float64))))
                              for k in rm},
               "counts_identical(ce_n,ce_nr,ce_used)": bool(all(np.array_equal(np.asarray(gm[k]), np.asarray(rm[k]))
                                                                 for k in ("ce_n", "ce_nr", "ce_used"))),
               "ref_used_mean_max": [float(np.mean(rm["ce_used"])), int(np.max(rm["ce_used"]))]}
        print("COMPARE", json.dumps(res), flush=True)
        if a.out:
          with open(a.out, "a") as f:
            f.write(json.dumps({"compare": res}) + "\n")


if __name__ == "__main__":
  main()
