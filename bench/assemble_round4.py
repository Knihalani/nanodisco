"""Assemble round-4 comparison: v3 baseline vs keyema gen20 vs iterread v4."""
import json, os

def load(p):
  try: return json.load(open(p))
  except Exception: return None

files = {
  "v3": "bench/fval_v4_nanodisco_rule_v3_adv.json",
  "keyema20": "bench/fval_v4_keyema_wave.json",
  "iterread_ckpt": "bench/fval_v4_iterread_wave.json",
  "v4_artifact": "bench/fval_v4_nanodisco_rule_v4.pkl.json",
}
keys = ["K150_det", "K150_stoch", "K150_noisy", "K300_det", "K300_stoch", "K300_noisy",
        "hidim_K150_det", "hidim_K150_stoch", "hidim_K150_noisy"]
rows = {}
for label, path in files.items():
  d = load(path)
  if not d: continue
  rows[label] = {k: d[k]["mean"] for k in keys if k in d}
  for ck in ("catch0", "catch1"):
    if ck in d: rows[label][ck] = d[ck]
print(f"{'metric':<22}" + "".join(f"{l:>14}" for l in rows))
for k in keys:
  print(f"{k:<22}" + "".join(f"{rows[l].get(k, float('nan')):>14.2f}" for l in rows))
for ck in ("catch0", "catch1"):
  line = f"{ck + ' pos/final':<22}"
  for l in rows:
    c = rows[l].get(ck)
    line += f"{(str(c['positive']) + '/' + format(c['final'], '.2f')) if c else '-':>14}"
  print(line)
