"""Assemble round-4 comparison table from validation jsons."""
import json, glob, os

def load(p):
  try: return json.load(open(p))
  except Exception: return None

rows = []
files = {
  "v3 baseline (no centering)": "bench/fval_v4_nanodisco_rule_v3_adv.json",
}
for label, path in files.items():
  d = load(path)
  if d: print(label, {k: v.get("mean") for k, v in d.items() if isinstance(v, dict) and "mean" in v})
print("files present:", [os.path.basename(p) for p in glob.glob("bench/fval_v4_*.json")])
