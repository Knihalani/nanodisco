"""Weight-space interpolation between two rules (a WiSE-FT-style post-hoc step).

  python bench/interp_rule.py OUT.pkl A.pkl[:key] B.pkl[:key] 0.25,0.5,0.75

Writes OUT.pkl = a copy of B's checkpoint dict (config, memconfig, agents, CE record,
so `apply_artifact_arch` sees exactly B's architecture) plus one rule per t under the
key `interp_<t>`:  rule_t = A + t * (B - A)  over every float array leaf.
  * t = 0 is A, t = 1 is B (both bitwise);
  * private record entries (`_ce_*`, ...) come from B;
  * a trainable that B has and A lacks (`ce_gate`, `nov_gain`: zero = absent) is scaled by t;
  * any other leaf only one side has is copied from that side.
Use it to the scoreboard as  OUT.pkl:interp_0.5.  Why: a wave can move far along directions
that help most groups and hurt a few (round 12: hidim).  Interpolating toward the start rule
trades gain for safety along a 1-D path; choose t on one seed set (scoreboard --rep-offset 20),
confirm on another (--rep-offset 40).
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np

ZERO_DEFAULT = ("ce_gate", "nov_gain")


def _load(spec):
  path, _, key = spec.partition(":")
  d = pickle.load(open(path, "rb"))
  return (d[key] if key else (d.get("best_rule") or d["rule"])), d


def _is_float(x):
  if isinstance(x, (dict, list, tuple, str)) or x is None:
    return False
  try:
    return np.asarray(x).dtype.kind == "f"
  except Exception:
    return False


def interp(a, b, t, path=""):
  if isinstance(b, dict):
    out = {}
    for k in b:
      sub = f"{path}/{k}"
      if str(k).startswith("_"):
        out[k] = b[k]
      elif isinstance(a, dict) and k in a:
        out[k] = interp(a[k], b[k], t, sub)
      elif k in ZERO_DEFAULT and _is_float(b[k]):
        out[k] = (np.asarray(b[k], np.float32) * np.float32(t)).astype(np.asarray(b[k]).dtype)
      else:
        print(f"interp: {sub} only in B, copied", file=sys.stderr)
        out[k] = b[k]
    if isinstance(a, dict):
      for k in a:
        if k not in b:
          print(f"interp: {path}/{k} only in A, copied", file=sys.stderr)
          out[k] = a[k]
    return out
  if _is_float(a) and _is_float(b) and np.shape(a) == np.shape(b):
    if t == 0.0:
      return a
    if t == 1.0:
      return b
    a32, b32 = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return (a32 + np.float32(t) * (b32 - a32)).astype(np.asarray(b).dtype)
  return b


def main():
  out_path, sa, sb, ts = sys.argv[1:5]
  ra, _ = _load(sa)
  rb, db = _load(sb)
  d = dict(db)
  d["interp_from"] = {"a": sa, "b": sb}
  for t in (float(x) for x in ts.split(",")):
    d[f"interp_{t:g}"] = interp(ra, rb, t)
    print(f"interp_{t:g}", flush=True)
  os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
  with open(out_path, "wb") as f:
    pickle.dump(d, f)
  print("wrote", out_path)


if __name__ == "__main__":
  main()
