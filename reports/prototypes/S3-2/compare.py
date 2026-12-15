"""Bitwise compare two S3-2 harness outputs.
Per-gen mean/sigma/fits/w/center/center_fg/elite (raw bytes), hist/best, and every leaf of
rule/best_rule/initial_rule/agents in both the returned and the written snapshot (raw bytes).
Optionally --file-bytes: also require the written pickle files to be byte-identical (flag off).
usage: python compare.py A.pkl B.pkl [--file-bytes]"""
import sys, pickle
import numpy as np

a = pickle.load(open(sys.argv[1], "rb")); b = pickle.load(open(sys.argv[2], "rb"))
file_bytes = "--file-bytes" in sys.argv
KEYS = ("mean", "sigma", "fits", "w", "center", "center_fg", "elite")
ok = len(a["trace"]) == len(b["trace"]) and (len(a["trace"]) > 0 or a["mode"] == "cma")
for g, (ta, tb) in enumerate(zip(a["trace"], b["trace"])):
  for k in KEYS:
    xa, xb = np.asarray(ta[k]), np.asarray(tb[k])
    if not (xa.dtype == xb.dtype and xa.shape == xb.shape and xa.tobytes() == xb.tobytes()):
      ok = False; print("DIFF gen", g, k)

def leaves(t, p=""):
  if isinstance(t, dict):
    for k in sorted(t, key=str):
      yield from leaves(t[k], f"{p}/{k}")
  elif isinstance(t, (list, tuple)):
    for i, v in enumerate(t):
      yield from leaves(v, f"{p}[{i}]")
  else:
    yield p, t

nleaf = 0
for src in ("ret", "file"):
  if sorted(a[src]) != sorted(b[src]):
    ok = False; print("DIFF keys", src, sorted(a[src]), sorted(b[src]))
  for k in sorted(a[src]):
    la, lb = list(leaves(a[src][k])), list(leaves(b[src].get(k)))
    if [p for p, _ in la] != [p for p, _ in lb]:
      ok = False; print("DIFF tree", src, k); continue
    for (p, xa), (_, xb) in zip(la, lb):
      xa, xb = np.asarray(xa), np.asarray(xb); nleaf += 1
      if not (xa.dtype == xb.dtype and xa.shape == xb.shape and xa.tobytes() == xb.tobytes()):
        ok = False; print("DIFF", src, k, p)
same_h = np.asarray(a["hist"]).tobytes() == np.asarray(b["hist"]).tobytes() and a["best"] == b["best"]
ok = ok and same_h
print("gens", len(a["trace"]), "trace keys", KEYS, "| hist/best equal", same_h, "| snapshot leaves compared", nleaf)
print("file keys A", a["file_keys"], "B", b["file_keys"])
print("file sha256 A", a["file_sha256"][:16], "B", b["file_sha256"][:16], "equal", a["file_sha256"] == b["file_sha256"])
if file_bytes:
  ok = ok and a["file_sha256"] == b["file_sha256"] and a["file_meta"] is None and b["file_meta"] is None
print("center per gen", a["hist"])
print("BITWISE", "IDENTICAL" if ok else "DIFFERENT")
