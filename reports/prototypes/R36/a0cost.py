"""R36 pure-compute table: exec s of the a0r{1,2} cells (ND_CE_ALPHA=0, 4 seeds, NPAR=1); min over reps, summed
over Asterix + Catch; also checks trajectories are identical to off (alpha 0)."""
import json
arms = ["off", "ce64", "ex128w2", "ex256w2", "ex256w5", "orc256", "ce64w2"]
envs = ["Asterix-MinAtar", "Catch-bsuite"]
T = {(a, e): [json.load(open(f"out/a0r{r}_{a}_{e}.json"))["timings"][0]["exec_s"] for r in (1, 2)] for a in arms for e in envs}
for e in envs:
  f0 = [s["final"] for s in json.load(open(f"out/a0r1_off_{e}.json"))["per_seed"]]
  for a in arms[1:]:
    if [s["final"] for s in json.load(open(f"out/a0r1_{a}_{e}.json"))["per_seed"]] != f0: print("DIFF vs off", a, e)
s = {a: sum(min(T[a, e]) for e in envs) for a in arms}
print("| arm | Asterix r1/r2 | Catch r1/r2 | sum(min) | vs ce64 | overhead over off |")
for a in arms:
  print(f"| {a} | {T[a,envs[0]][0]:.1f}/{T[a,envs[0]][1]:.1f} | {T[a,envs[1]][0]:.1f}/{T[a,envs[1]][1]:.1f} | "
        f"{s[a]:.1f} | x{s[a]/s['ce64']:.3f} | {s[a]-s['off']:+.1f} |")
