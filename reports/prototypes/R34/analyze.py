"""R34 analysis.  usage: python analyze.py res/truth_on.pkl res/truth_off.pkl [SEEDS]
Δ in pp of the group's start-off regret (mean over 16 units); Δ% vs start+CE for the
'does discovery add on top of CE' table.  hier CI = crossed bootstrap over seeds and units
(units = sset x scenario, 16 per group, shared across seeds by CRN); u = units only."""
import sys, os, pickle, glob
import numpy as np
RES = os.path.expanduser("~/exp/R34/res")
on = pickle.load(open(sys.argv[1], "rb")); off = pickle.load(open(sys.argv[2], "rb"))
SEEDS = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 2, 3, 4, 5]
G = ["base16", "chainlike", "manyact", "fewact", "hidim", "s24a6", "hidimlong"]
SEARCH = G[:5]
NB = 4000
rng = np.random.default_rng(0)

def regs(tr, metric):
  """{name: {group: (16,) per-unit regret}}"""
  out = {n: {} for n in tr["names"]}
  for g in G:
    per = []
    for ss in (0, 1):
      c = tr["curves"][(g, ss)]  # (R, 8, K)
      c = c if metric == "whole" else c[..., -25:]
      per.append(-np.nanmean(c, axis=-1))  # (R, 8)
    per = np.concatenate(per, axis=1)  # (R, 16)
    for i, n in enumerate(tr["names"]):
      out[n][g] = per[i]
  return out

def boot(D, groups):
  """D: {g: (S, U)} per-seed per-unit deltas.  Returns pt, hier CI, unit CI, per-seed means (avg over groups)."""
  S = next(iter(D.values())).shape[0]
  pt = np.mean([D[g].mean() for g in groups])
  per_seed = np.mean([D[g].mean(1) for g in groups], axis=0)
  hb, ub = [], []
  for _ in range(NB):
    si = rng.integers(0, S, S)
    hv, uv = [], []
    for g in groups:
      U = D[g].shape[1]; ui = rng.integers(0, U, U)
      hv.append(D[g][si][:, ui].mean()); uv.append(D[g][:, ui].mean())
    hb.append(np.mean(hv)); ub.append(np.mean(uv))
  return pt, np.percentile(hb, [2.5, 97.5]), np.percentile(ub, [2.5, 97.5]), per_seed

def fmt(r, seeds=True):
  pt, h, u, ps = r
  s = f"{pt:+.1f} [{h[0]:+.1f},{h[1]:+.1f}] u[{u[0]:+.1f},{u[1]:+.1f}]"
  return s + ("; " + "/".join(f"{x:+.1f}" for x in ps) if seeds else "")

lines = []
P = lambda *a: lines.append(" ".join(str(x) for x in a))
for metric in ("whole", "late25"):
  Ron, Roff = regs(on, metric), regs(off, metric)
  den = {g: Roff["start"][g].mean() for g in G}          # start-off regret (pp denominator)
  den_ce = {g: Ron["start"][g].mean() for g in G}        # start+CE regret (% denominator)
  def rule(mode, arm, s): return (Ron if mode == "ce" else Roff)[f"{arm}{s}" if arm != "start" else "start"]
  def delta(a, b, denom):
    # a, b: (mode, arm); returns {g: (S, U)} in % of denom
    return {g: np.stack([(rule(*a, s)[g] - rule(*b, s)[g]) / denom[g] * 100 for s in SEEDS]) for g in G}
  P(f"\n==================== metric: {metric} ====================")
  P("Absolute regret (mean of 16 units):")
  P("group      start   start+CE  OFF(off)  OFF+CE  FIX3(CE)")
  for g in G:
    P(f"{g:10s} {den[g]:.4f}  {den_ce[g]:.4f}   {np.mean([Roff[f'OFF{s}'][g].mean() for s in SEEDS]):.4f}  "
      f"{np.mean([Ron[f'OFF{s}'][g].mean() for s in SEEDS]):.4f}  {np.mean([Ron[f'FIX{s}'][g].mean() for s in SEEDS]):.4f}")
  comps = [
    ("PRIMARY FIX3(CE) - OFF+CE  [pp start-off]", ("ce", "FIX"), ("ce", "OFF"), den),
    ("FIX3(CE) - OFF(off)  (R33-style main) [pp]", ("ce", "FIX"), ("off", "OFF"), den),
    ("OFF+CE - OFF(off)  (bolt-on CE gain) [pp]", ("ce", "OFF"), ("off", "OFF"), den),
    ("FIX3(CE) - start+CE  [% of start+CE]", ("ce", "FIX"), ("ce", "start"), den_ce),
    ("OFF+CE - start+CE  [% of start+CE]", ("ce", "OFF"), ("ce", "start"), den_ce),
    ("OFF(off) - start(off)  [% of start-off]", ("off", "OFF"), ("off", "start"), den),
    ("start+CE - start(off) [%] (no seed component)", ("ce", "start"), ("off", "start"), den),
  ]
  for title, a, b, dn in comps:
    D = delta(a, b, dn)
    P(f"\n-- {title}")
    for g in G:
      P(f"  {g:10s} {fmt(boot(D, [g]))}")
    P(f"  {'mean5srch':10s} {fmt(boot(D, SEARCH))}")
    P(f"  {'heldout2':10s} {fmt(boot(D, ['s24a6', 'hidimlong']))}")
    P(f"  {'all-7':10s} {fmt(boot(D, G))}")
# search-side diagnostics
P("\n==================== search diagnostics ====================")
P("s/gen (median over gens>=1) and gen0 (incl. compile), per seed:")
ratios = []
for s in SEEDS:
  r = {}
  for arm in ("OFF", "FIX3"):
    d = pickle.load(open(f"{RES}/search_{arm}_s{s}.pkl", "rb"))
    r[arm] = (np.median(d["gen_t"][1:]), d["gen_t"][0], d["wall"], d["ce_record"])
  ratios.append(r["FIX3"][0] / r["OFF"][0])
  P(f"  s{s}: OFF {r['OFF'][0]:.1f} s/gen (gen0 {r['OFF'][1]:.0f}s, wall {r['OFF'][2]:.0f}s) | FIX3 {r['FIX3'][0]:.1f} s/gen "
    f"(gen0 {r['FIX3'][1]:.0f}s, wall {r['FIX3'][2]:.0f}s) | ratio {ratios[-1]:.3f} | FIX3 CE record {r['FIX3'][3]}")
P(f"  FIX3/OFF s/gen ratio: mean {np.mean(ratios):.3f}, range {min(ratios):.3f}-{max(ratios):.3f}")
P("\nProxy trajectory: in-run centre validation per group (higher = better; FIX3 evaluated WITH CE, so compare")
P("within-arm change from gen0).  Mean over seeds; columns = gens.  Also adversarial weights at last gen.")
for arm in ("OFF", "FIX3"):
  ds = [pickle.load(open(f"{RES}/search_{arm}_s{s}.pkl", "rb")) for s in SEEDS]
  cf = np.stack([np.stack(d["center_fg"]) for d in ds])  # (S, gens, 5)
  ng = cf.shape[1]; gens = [0, 4, 9, 14, 19, 24, ng - 1]
  P(f" {arm}: gens {[g for g in gens if g < ng]}")
  for j, g in enumerate(SEARCH):
    P(f"   {g:10s} " + " ".join(f"{cf[:, i, j].mean():+.3f}" for i in gens if i < ng) +
      f"   Δ(last-gen0) per seed: " + "/".join(f"{x:+.3f}" for x in cf[:, -1, j] - cf[:, 0, j]))
  P(f"   {'mean5':10s} " + " ".join(f"{cf[:, i].mean():+.3f}" for i in gens if i < ng) +
    f"   Δ per seed: " + "/".join(f"{x:+.3f}" for x in cf[:, -1].mean(1) - cf[:, 0].mean(1)))
  w = np.stack([d["w"][-1] for d in ds])
  P(f"   adv w last gen (mean over seeds): " + " ".join(f"{g}={x:.3f}" for g, x in zip(SEARCH, w.mean(0))))
  P(f"   sigma last gen: " + "/".join(f"{d['sigma'][-1]:.4f}" for d in ds))
txt = "\n".join(lines)
print(txt)
open(f"{RES}/analysis.txt", "w").write(txt)
