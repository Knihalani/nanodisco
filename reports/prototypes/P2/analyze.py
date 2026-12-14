"""Ranking fidelity + selection gain at equal compute, from collected curves."""
import sys, pickle, glob, json, itertools
import numpy as np
from scipy.stats import spearmanr

def curve_fit(v):  # numpy replica of blackbox_groups curve_fitness, v (..., K)
  late = v[..., -8:]
  latemin = np.min(np.where(np.isfinite(late), late, -1.0), axis=-1)
  with np.errstate(all="ignore"):
    return 0.25 * np.nanmean(v, -1) + 0.35 * np.nanmean(v[..., -25:], -1) + 0.40 * latemin

def load(shift, tag):
  f = glob.glob(f"/root/exp/P2/data/curves_s{shift}_{tag}.pkl")[0]
  return pickle.load(open(f, "rb"))
tag = sys.argv[1] if len(sys.argv) > 1 else "N40_S20_K61_B16"
opt_shift = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ref_shifts = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [5000]
opt = load(opt_shift, tag)
refs = [load(s_, tag) for s_ in ref_shifts]
ref = {"KM": refs[0]["KM"], "curves": {g: np.concatenate([r["curves"][g] for r in refs], 1) for g in refs[0]["curves"]}}
G = list(opt["curves"].keys())
if len(sys.argv) > 4: G = [g for g in G if g in sys.argv[4].split(",")]
Kgrid = [k for k in range(6, opt["KM"] + 1) if (k - 1) % 5 == 0]
# per-scenario fitness tables F[g] (N, S, K-index)
def table(d):
  return {g: np.stack([curve_fit(d["curves"][g][..., :k]) for k in Kgrid], -1) for g in G}
FO, FR = table(opt), table(ref)
N, S = FO[G[0]].shape[:2]
KM = opt["KM"]; ki = {k: i for i, k in enumerate(Kgrid)}
SR = FR[G[0]].shape[1]
refscore = np.mean([FR[g][:, :, ki[KM]].mean(1) for g in G], 0)
# noise ceiling: split-half reference reliability
h1 = np.mean([FR[g][:, :SR // 2, ki[KM]].mean(1) for g in G], 0); h2 = np.mean([FR[g][:, SR // 2:, ki[KM]].mean(1) for g in G], 0)
optfull = np.mean([FO[g][:, :, ki[KM]].mean(1) for g in G], 0)
mu_frac = 0.25
def overlap(a, b, m):
  return len(set(np.argsort(-a)[:m]) & set(np.argsort(-b)[:m])) / m
SR = FR[G[0]].shape[1]
print(f"N={N} option-pool S={S} (shift {opt_shift}) ref S={SR} (shifts {ref_shifts}) groups={G} KM={KM}")
print("K-transfer: spearman( option-pool mean over all", S, "scen at K, ref at K61 )")
for k in Kgrid:
  if k >= 11:
    sk = np.mean([FO[g][:, :, ki[k]].mean(1) for g in G], 0)
    print(f"  K{k}: {spearmanr(sk, refscore)[0]:.3f}", " per-group:", [round(spearmanr(FO[g][:, :, ki[k]].mean(1), FR[g][:, :, ki[KM]].mean(1))[0], 2) for g in G])
print(f"split-half ref ({SR//2} vs {SR//2} scen) spearman", round(spearmanr(h1, h2)[0], 3),
      "| opt pool all-scen vs ref spearman", round(spearmanr(optfull, refscore)[0], 3), "top-q overlap", overlap(optfull, refscore, N // 4))
# variance decomposition at K=KM and K=21 (per scenario-sample)
for k in (21, KM):
  for g in G:
    x = FO[g][:, :, ki[k]]
    between = np.var(x.mean(1)) - np.mean(np.var(x, 1, ddof=1)) / S
    noise = np.mean(np.var(x, 1, ddof=1))
    print(f"  K{k} {g}: per-scen noise/between var ratio {noise / max(between, 1e-12):.1f}")
rng = np.random.default_rng(0)
R = 400
def fam_subset(n):  # rotating families: contiguous block of scenarios (families cycle i % 8 within a pool)
  o = rng.integers(S); return [(o + j) % S for j in range(n)]
def option_scores(members, n_scen, sched):
  """sched: list of (K, frac).  Returns (rank-order over members best-first, scores, cost_per_member_avg)."""
  P = len(members)
  scen = {g: fam_subset(n_scen) for g in G}
  def sc(k, idx):
    return np.mean([FO[g][idx][:, scen[g], ki[k]].mean(1) for g in G], 0)
  idx = np.array(members)
  fits = sc(sched[0][0], idx); rung = np.zeros(P, int); act = np.arange(P); cost = P * sched[0][0]
  for r in range(1, len(sched)):
    kprev, (kr, frac) = sched[r - 1][0], sched[r]
    nk = max(1, int(np.ceil(frac * P)))
    keep = act[np.argsort(-fits[act])[:nk]]
    fits = fits.copy(); fits[keep] = sc(kr, idx[keep]); rung[keep] = r; act = keep
    cost += nk * (kr - kprev)
  order = np.lexsort((-fits, -rung))
  return order, fits, n_scen * cost / P
def eval_fixed(n_scen, sched):
  sp, ov, cost = [], [], 0
  for _ in range(R):
    order, fits, cost = option_scores(list(range(N)), n_scen, sched)
    pos = np.empty(N); pos[order] = -np.arange(N)
    sp.append(spearmanr(pos, refscore)[0]); ov.append(len(set(order[:N // 4]) & set(np.argsort(-refscore)[:N // 4])) / (N // 4))
  return np.mean(sp), np.mean(ov), cost
zref = (refscore - refscore.mean()) / refscore.std()
def sel_gain(P, n_scen, sched, R=R):
  g = []
  for _ in range(R):
    mem = rng.choice(N, P, replace=False)
    order, _, _ = option_scores(list(mem), n_scen, sched)
    m = max(1, P // 4)
    g.append(zref[mem[order[:m]]].mean())
  return np.mean(g), np.std(g) / np.sqrt(R)
def oracle_gain(P, R=R):
  return np.mean([np.sort(zref[rng.choice(N, P, replace=False)])[::-1][:max(1, P // 4)].mean() for _ in range(R)])
base_cost = 6 * KM
OPTS = [
  ("baseline 6scen K61 (prod analog 6xK150)", 6, [(KM, 1.0)]),
  ("OS1 1scen/grp K21 (=K50)", 1, [(21, 1.0)]),
  ("OS1 2scen/grp K21", 2, [(21, 1.0)]),
  ("OS1 2scen/grp K31", 2, [(31, 1.0)]),
  ("2scen K61", 2, [(KM, 1.0)]),
  ("3scen K61", 3, [(KM, 1.0)]),
  ("eqC 17scen K21", 17, [(21, 1.0)]),
  ("eqC 12scen K31", 12, [(31, 1.0)]),
  ("eqC 9scen K41", 9, [(41, 1.0)]),
  ("SH 6scen 21/41/61 1/.5/.25", 6, [(21, 1.0), (41, 0.5), (KM, 0.25)]),
  ("SH 10scen 21/41/61 (eqC)", 10, [(21, 1.0), (41, 0.5), (KM, 0.25)]),
  ("SH 2scen 21/41/61", 2, [(21, 1.0), (41, 0.5), (KM, 0.25)]),
  ("SH 6scen 21/61 1/.25", 6, [(21, 1.0), (KM, 0.25)]),
  ("SH 3scen 21/41/61", 3, [(21, 1.0), (41, 0.5), (KM, 0.25)]),
  ("SH 6scen 41/61 1/.25", 6, [(41, 1.0), (KM, 0.25)]),
  ("SH 8scen 41/61 1/.25 (eqC)", 8, [(41, 1.0), (KM, 0.25)]),
  ("SH 7scen 31/46/61 1/.5/.25 (eqC)", 7, [(31, 1.0), (46, 0.5), (KM, 0.25)]),
  ("SH 12scen 31/41 1/.25 (eqC)", 12, [(31, 1.0), (41, 0.25)]),
  ("eqC 8scen K46", 8, [(46, 1.0)]),
  ("eqC 7scen K51", 7, [(51, 1.0)]),
  ("4scen K41", 4, [(41, 1.0)]),
]
rows = []
print("\n== Fixed population (all N candidates): ranking fidelity vs independent high-fidelity reference ==")
print(f"{'option':40s} {'cost':>6s} {'spearman':>9s} {'topQ':>6s}")
for name, ns, sch in OPTS:
  sp, ov, cost = eval_fixed(ns, sch)
  rows.append(dict(name=name, cost=cost / base_cost, spearman=sp, topq=ov))
  print(f"{name:40s} {cost / base_cost:6.3f} {sp:9.3f} {ov:6.3f}")
print("\n== Equal compute per generation (budget = P0=10 members x baseline): selection gain (z of ref fitness of selected top-quarter) ==")
P0 = 10
print("oracle (exact ref ranking) gain P=10:", round(oracle_gain(10), 3), "P=20:", round(oracle_gain(20), 3), "P=40:", round(oracle_gain(40), 3))
for name, ns, sch in OPTS:
  c = [r for r in rows if r["name"] == name][0]["cost"]
  P = int(min(N, round(P0 / c)))
  spare = (P0 / c) / P
  gm, ge = sel_gain(P, ns, sch)
  g10, _ = sel_gain(P0, ns, sch)
  print(f"{name:40s} pop@eqC={P:3d} spare_x={spare:5.2f}  gain={gm:.3f}±{ge:.3f}  (gain at pop10: {g10:.3f})")
