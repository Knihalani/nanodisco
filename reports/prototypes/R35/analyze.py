"""R35 analysis: python analyze.py ART BASE ARM1 ARM2 ...  (arms are out/<art>_<arm>_<env>.json)
z (R31): per env, mean paired diff / pooled seed SD of the two arms, winsorised at +-3; bootstrap CI over envs."""
import sys, json, glob, os, numpy as np
D = os.path.dirname(os.path.abspath(__file__))
ENVS = ["Breakout-MinAtar", "Asterix-MinAtar", "Freeway-MinAtar", "Seaquest-MinAtar", "SpaceInvaders-MinAtar",
        "Catch-bsuite", "DeepSea-bsuite", "DiscountingChain-bsuite", "SimpleBandit-bsuite", "FourRooms-misc",
        "MemoryChain-bsuite"]
rng = np.random.default_rng(0)

def load(arm, art, env):
  p = f"{D}/out/{art}_{arm}_{env}.json"
  if not os.path.exists(p):
    return None
  r = json.load(open(p))
  return r

def zcell(a, b):
  d = b - a
  sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
  z = 0.0 if sd < 1e-12 else float(np.clip(d.mean() / sd, -3, 3))
  bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
  lo, hi = np.percentile(bs, [2.5, 97.5])
  return z, d.mean(), lo, hi, int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())

def main(art, base, arms, metric="final", envs=ENVS):
  out = {}
  for arm in arms:
    zs, rows = [], []
    for env in envs:
      A, B = load(base, art, env), load(arm, art, env)
      if A is None or B is None:
        continue
      a = np.array([s[metric] for s in A["per_seed"]]); b = np.array([s[metric] for s in B["per_seed"]])
      n = min(len(a), len(b)); a, b = a[:n], b[:n]
      z, m, lo, hi, up, dn, tie = zcell(a, b)
      flag = "++" if lo > 0 else ("**" if hi < 0 else "")
      tA = A["timings"][0]; tB = B["timings"][0]
      rows.append((env, a.mean(), m, lo, hi, up, dn, tie, z, flag, tA["compile_s"], tA["exec_s"], tB["compile_s"], tB["exec_s"]))
      zs.append(z)
    zs = np.array(zs)
    if len(zs):
      bz = [zs[rng.integers(0, len(zs), len(zs))].mean() for _ in range(4000)]
      ci = np.percentile(bz, [2.5, 97.5])
    else:
      ci = (np.nan, np.nan)
    out[arm] = (zs, ci, rows)
    print(f"\n### {art}: {arm} vs {base}  mean z {zs.mean() if len(zs) else np.nan:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]  "
          f"up/down/tie(z) {int((zs>0.05).sum())}/{int((zs<-0.05).sum())}/{int((abs(zs)<=0.05).sum())}  n_env={len(zs)}")
    print("| env | base mean | diff [95% CI] | up/dn/tie | z | flag | base comp/exec s | arm comp/exec s |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
      print(f"| {r[0]} | {r[1]:.4f} | {r[2]:+.4f} [{r[3]:+.4f}, {r[4]:+.4f}] | {r[5]}/{r[6]}/{r[7]} | {r[8]:+.2f} | {r[9]} | "
            f"{r[10]:.0f}/{r[11]:.0f} | {r[12]:.0f}/{r[13]:.0f} |")
  return out

if __name__ == "__main__":
  art, base, *arms = sys.argv[1:]
  metric = os.environ.get("METRIC", "final")
  main(art, base, arms, metric)
