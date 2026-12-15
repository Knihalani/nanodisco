"""Generate final comparison table: nano final artifact vs disco103 reference, all envs."""
import json, sys, collections

tag = sys.argv[1] if len(sys.argv) > 1 else "final"
nano = json.load(open(f"bench/finalbench_{tag}.json"))
agg = collections.defaultdict(list)
errs = collections.defaultdict(list)
for k, v in nano.items():
    env, seed = k.rsplit("|", 1)
    if "error" in v:
        # previously skipped silently, so a broken env vanished from the table
        errs[env].append((seed, v["error"]))
        continue
    agg[env].append(v)

print("| Environment | NanoDisco final (mean±std) | Nano peak | Disco103 final | Disco peak | Nano wall | Speedup |")
print("|---|---|---|---|---|---|---|")
rows = []
for env in sorted(agg):
    fins = [x["final"] for x in agg[env]]
    peaks = [x["peak"] for x in agg[env]]
    walls = [x["wall"] for x in agg[env]]
    mf = sum(fins) / len(fins)
    sf = (sum((x - mf) ** 2 for x in fins) / len(fins)) ** 0.5
    mp = sum(peaks) / len(peaks)
    mw = sum(walls) / len(walls)
    try:
        dd = json.load(open(f"bench/disco103_{env}.json"))
        gc = dd.get("greedy_curve") or dd.get("curve") or []
        vals = [v for _, v in gc] if gc and len(gc[0]) == 2 else [v for _, v, *_ in gc]
        dfin = sum(vals[-4:]) / 4 if vals else float("nan")
        dpeak = max(vals) if vals else float("nan")
        dwall = dd.get("bench_wall_time") or dd.get("wall_time_s") or 0
    except Exception:
        dfin, dpeak, dwall = float("nan"), float("nan"), 0
    speedup = f"{dwall/mw:.0f}x" if dwall and mw else "—"
    print(f"| {env} | {mf:.4f} ± {sf:.4f} | {mp:.4f} | {dfin:.4f} | {dpeak:.4f} | {mw:.0f}s | {speedup} |")
for env in sorted(errs):
    n_ok = len(agg.get(env, []))
    msg = errs[env][0][1].replace("|", "/").replace("\n", " ")[:80]
    print(f"| {env} | **ERROR** {len(errs[env])}/{len(errs[env]) + n_ok} seeds failed: {msg} | — | — | — | — | — |")
if errs:
    print(f"WARNING: {len(errs)} env(s) with failed runs: {', '.join(sorted(errs))}", file=sys.stderr)
