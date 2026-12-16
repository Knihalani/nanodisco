"""R36: same-machine re-pairing. The container restarted at ~01:11; arms finished after that ran on a host whose
XLA:CPU numerics differ (cal_ce64 reruns != v2_ce64 on 7/11 envs). Build 'ce64m' = ce64 from the same host as each
arm's cell, and report z of ce64w2 / ex256w5 against it.  Pre-restart cells: ce64w2 Asterix + SimpleBandit."""
import sys, json, shutil, os, numpy as np
sys.argv = ["x"]; import analyze as A
import io, contextlib
D = os.path.dirname(os.path.abspath(__file__))
PRE = {("ce64w2", "Asterix-MinAtar"), ("ce64w2", "SimpleBandit-bsuite")}
for arm in ("ce64w2", "ex256w5"):
  for e in A.ENVS:
    src = f"{D}/out/v2_ce64_{e}.json" if (arm, e) in PRE else f"{D}/out/cal_ce64_{e}.json"
    shutil.copy(src, f"{D}/out/v2_ce64m{arm}_{e}.json")
rng = np.random.default_rng(1)
for arm in ("ce64w2", "ex256w5"):
  with contextlib.redirect_stdout(io.StringIO()):
    o = A.main("v2", f"ce64m{arm}", [arm])
  zs, ci, rows = o[arm]
  print(f"\n{arm} vs same-host ce64: mean z {zs.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
  print("| env | z |"); print("|---|---|")
  for r in rows:
    print(f"| {r[0].split('-')[0]} | {r[8]:+.2f}{'+' if r[9]=='++' else '-' if r[9]=='**' else ''} |")
  z = dict((r[0], r[8]) for r in rows)
  for nm, g in (("MinAtar", A.ENVS[:5]), ("bsuite/misc", A.ENVS[5:])):
    v = np.array([z[x] for x in g]); b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(4000)]
    print(f"{nm}: {v.mean():+.2f} [{np.percentile(b,2.5):+.2f}, {np.percentile(b,97.5):+.2f}]")
# machine noise floor: same arm, two hosts
with contextlib.redirect_stdout(io.StringIO()):
  for e in A.ENVS: shutil.copy(f"{D}/out/cal_ce64_{e}.json", f"{D}/out/v2_ce64cal_{e}.json")
  o = A.main("v2", "ce64", ["ce64cal"])
zs, ci, rows = o["ce64cal"]
print(f"\nmachine noise: ce64 (new host) vs ce64 (old host): mean z {zs.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}], "
      f"mean |z| {np.abs(zs).mean():.2f}; per env " + ", ".join(f"{r[0].split('-')[0]} {r[8]:+.2f}" for r in rows))
