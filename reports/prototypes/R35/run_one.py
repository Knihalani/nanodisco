"""R35 cell runner: python run_one.py ENV ARTIFACT NSEEDS OUT.json [SEED0]
Arm is selected by env vars (ND_CE_PLAN, ND_CE_SLOTS, ND_CE_THETA, ND_CE_DESC, ND_CE_RECENTER,
ND_CE_EVICT, ND_CE_DIAG).  suite.run_bench_seeds, exact path, final_bench defaults
(inner_steps=400, batch=32, horizon=20), KEY_EMA=True, ITER_READS=1 (as final_bench / R31)."""
import sys, os, json, time
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
REPO = os.environ.get("R35_TREE", "/home/user/nanodisco")
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np, jax
from nanodisco import rule_episodic
rule_episodic.KEY_EMA = True
rule_episodic.ITER_READS = 1
from nanodisco import suite

env, art, nseeds, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0
seeds = tuple(range(seed0, seed0 + nseeds))
timings = []
t0 = time.time()
res = suite.run_bench_seeds(env, artifact=f"artifacts/nanodisco_rule_{art}.pkl", seeds=seeds, inner_steps=400,
                            exact=True, timings=timings)
wall = time.time() - t0
rec = {"env": env, "art": art, "seeds": list(seeds), "wall_s": wall, "timings": timings,
       "flags": {k: os.environ.get(k) for k in ("ND_CE_PLAN", "ND_CE_SLOTS", "ND_CE_THETA", "ND_CE_DESC",
                                                "ND_CE_RECENTER", "ND_CE_EVICT", "ND_CE_ALPHA", "ND_CE_DIAG")},
       "per_seed": []}
for r in res:
  vals = [v for _, v, _ in r["curve_interactions_greedyreturn"]]
  rec["per_seed"].append({"seed": r["seed"], "final": float(np.mean(vals[-4:])), "peak": float(max(vals)),
                          "curve": vals})
if getattr(rule_episodic, "CE_DIAG", False):
  # one callback per inner step: (cids (T,B), obs-hash (T,B,2), blocked (T,B), used (B,))
  sink = rule_episodic.CE_DIAG_SINK
  per = len(sink) // len(seeds)
  diag = []
  for si in range(len(seeds)):
    chunk = sink[si * per:(si + 1) * per]
    cids = np.concatenate([c[0] for c in chunk], 0)       # (S,B)
    oh = np.concatenate([c[1] for c in chunk], 0)          # (S,B,2)
    blk = np.concatenate([c[2] for c in chunk], 0)
    used = chunk[-1][3]
    lanes = []
    for b in range(cids.shape[1]):
      ids = [tuple(np.round(x, 2)) for x in oh[:, b]]
      first_slot, slot_obs, obs_slots = {}, {}, {}
      merged = 0
      for o, s in zip(ids, cids[:, b]):
        s = int(s)
        if o not in first_slot:
          first_slot[o] = s
          if s in slot_obs and len(slot_obs[s]) > 0:
            merged += 1
        slot_obs.setdefault(s, set()).add(o)
        obs_slots.setdefault(o, set()).add(s)
      cnt = np.bincount(cids[:, b], minlength=int(cids.max()) + 1).astype(float)
      p = cnt[cnt > 0] / cnt.sum()
      ent = float(-(p * np.log(p)).sum())
      lanes.append({"used": int(used[b]), "eff": float(np.exp(ent)), "ent": ent, "distinct_obs": len(first_slot),
                    "merge_rate": merged / max(1, len(first_slot)),
                    "split_rate": float(np.mean([len(v) > 1 for v in obs_slots.values()])),
                    "blocked_frac": float(blk[:, b].mean())})
    diag.append({k: float(np.mean([l[k] for l in lanes])) for k in lanes[0]})
  rec["diag"] = diag
json.dump(rec, open(out, "w"))
print(json.dumps({"env": env, "wall": round(wall, 1), "compile": round(timings[0]["compile_s"], 1),
                  "exec": round(timings[0]["exec_s"], 1),
                  "final_mean": float(np.mean([p["final"] for p in rec["per_seed"]])),
                  **({"diag": rec["diag"]} if "diag" in rec else {})}), flush=True)
