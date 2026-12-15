import sys, numpy as np
sys.argv = ["x"]; import analyze as A
arms = ["ce64", "ex64", "orc64", "rec64", "ex96s10", "ce256", "orc256"]
import io, contextlib
for base, lst in (("off", arms), ("ce64", arms[1:])):
  with contextlib.redirect_stdout(io.StringIO()):
    out = A.main("v2", base, lst)
  print(f"\nz vs {base} (flag: + = per-env CI>0, - = CI<0)")
  print("| env | " + " | ".join(lst) + " |"); print("|---|" + "---|" * len(lst))
  for i, env in enumerate(A.ENVS):
    cells = []
    for a in lst:
      r = [x for x in out[a][2] if x[0] == env][0]
      cells.append(f"{r[8]:+.2f}{'+' if r[9]=='++' else '-' if r[9]=='**' else ''}")
    print(f"| {env.split('-')[0]} | " + " | ".join(cells) + " |")
  print("| **mean z [CI]** | " + " | ".join(f"**{out[a][0].mean():+.2f}** [{out[a][1][0]:+.2f},{out[a][1][1]:+.2f}]" for a in lst) + " |")
