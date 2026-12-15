"""Bitwise compare of s4_0_run.py outputs.

Usage: python s4_0_compare.py REF.pkl NEW.pkl [NEW_PART2.pkl]
If NEW_PART2 is given, NEW is the first segment (gens 0..a-1) and NEW_PART2 the
resumed segment (gens a..N-1); their traces are concatenated and the final
rule / hist / best are taken from NEW_PART2.
Compares per-gen mean/sigma/fits/w/center/center_fg/elite as raw bytes, plus
final rule, best_rule (every leaf, raw bytes), hist and best.  With --diag both
files' diag records (except t_gen) are also compared bytewise.
"""
import sys, pickle
import numpy as np
import jax

args = [x for x in sys.argv[1:] if not x.startswith("--")]
cmp_diag = "--diag" in sys.argv
ref = pickle.load(open(args[0], "rb"))
new = pickle.load(open(args[1], "rb"))
if len(args) > 2:
  p2 = pickle.load(open(args[2], "rb"))
  trace = new["trace"] + p2["trace"]
  if cmp_diag:
    d1, d2 = new["diag"], p2["diag"]
    diag = {k: np.concatenate([d1[k], d2[k]]) for k in d1}
  final = p2
else:
  trace = new["trace"]; final = new; diag = new.get("diag")


def b(v):
  if v is None:
    return b"None"
  return np.asarray(v).tobytes() + str(np.asarray(v).dtype).encode() + str(np.shape(v)).encode()


bad = 0
assert len(ref["trace"]) == len(trace), (len(ref["trace"]), len(trace))
for g, (r, n) in enumerate(zip(ref["trace"], trace)):
  for k in ("mean", "sigma", "fits", "w", "center", "center_fg", "elite"):
    if b(r[k]) != b(n[k]):
      bad += 1; print("DIFF gen", g, k)
for name in ("rule", "best_rule"):
  lr, tr = jax.tree.flatten(ref[name]); ln, tn = jax.tree.flatten(final[name])
  if tr != tn:
    bad += 1; print("DIFF treedef", name)
  for i, (x, y) in enumerate(zip(lr, ln)):
    if b(x) != b(y):
      bad += 1; print("DIFF", name, "leaf", i)
if b(np.array(ref["hist"])) != b(np.array(final["hist"])):
  bad += 1; print("DIFF hist")
if b(ref["best"]) != b(final["best"]):
  bad += 1; print("DIFF best")
if cmp_diag:
  rd = ref["diag"]
  for k in rd:
    if k == "t_gen":
      continue
    if b(rd[k]) != b(diag[k]):
      bad += 1; print("DIFF diag", k)
  print("diag keys compared", len(rd) - 1)
print("gens", len(trace), "rule leaves", len(jax.tree.leaves(ref["rule"])),
      "final sigma", trace[-1]["sigma"], "best", final["best"])
print("BITWISE_IDENTICAL" if bad == 0 else "MISMATCH %d" % bad)
sys.exit(0 if bad == 0 else 1)
