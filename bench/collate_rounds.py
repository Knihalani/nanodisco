"""Collate validation results across rounds into one comparison table."""
import os, re, json

def parse_fval(path):
    out = {}
    try:
        for line in open(path):
            if "Warn" in line: continue
            parts = line.split()
            if len(parts) >= 4 and parts[0] in ("std", "hidim") and parts[1].startswith("K"):
                try: out[" ".join(parts[:3])] = float(parts[3])
                except ValueError: pass
            elif parts[:1] == ["catch"] and len(parts) >= 5:
                out[parts[1].rstrip(":") + " pos"] = float(parts[3])
                out[parts[1].rstrip(":") + " final"] = float(parts[5])
    except FileNotFoundError:
        pass
    return out

def parse_chain(path):
    out = {}
    try:
        for line in open(path):
            m = re.match(r"(chain\d+) final regret: \[([\d.,\s]+)\]", line)
            if m:
                vals = [float(x) for x in m.group(2).split(",")]
                out[m.group(1)] = sum(vals) / len(vals)
    except FileNotFoundError:
        pass
    return out

rounds = {
    "v4": ("logs/fval_keyema_gen20.log", None),
    "r6_gen19": ("logs/fval_gen19mid.log", None),
    "r6_final": ("logs/fval_coresub2_wave.log", "logs/chain_coresub2_wave.log"),
    "r9_final": ("logs/fval_round9_wave.log", "logs/chain_round9_wave.log"),
    "r10_final": ("logs/fval_round10_wave.log", "logs/chain_round10_wave.log"),
}
data = {}
for name, (fv, ch) in rounds.items():
    d = parse_fval(fv)
    if ch: d.update(parse_chain(ch))
    if d: data[name] = d

keys = sorted({k for d in data.values() for k in d})
print(f"{'cell':<22}" + "".join(f"{n:>12}" for n in data))
for k in keys:
    row = f"{k:<22}"
    for n in data:
        v = data[n].get(k)
        row += f"{v:>12.2f}" if v is not None else f"{'—':>12}"
    print(row)
