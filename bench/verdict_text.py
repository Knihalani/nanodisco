"""Compute the verdict text from master data."""
import json

master = json.load(open("bench/full_benchmark_master.json"))
wins, losses, ties = [], [], []
for env, m in sorted(master.items()):
    if m["disco"] is None:
        continue
    nf = m["nano"]["final_mean"]
    df = m["disco"]["final"]
    rnd = m["random"] if m["random"] is not None else 0
    # skip degenerate
    if env in ("CartPole-v1",):
        continue
    scale = max(abs(rnd), abs(df), 1e-3)
    if nf > df + 0.15 * scale:
        wins.append(env)
    elif df > nf + 0.15 * scale:
        losses.append(env)
    else:
        ties.append(env)
print("NANO WINS:", wins)
print("TIES:", ties)
print("DISCO WINS:", losses)
