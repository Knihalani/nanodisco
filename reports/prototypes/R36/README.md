# R36 scripts: CE capacity at CE-64 cost

The harness is the R35 one in `reports/prototypes/R35/`. `analyze.py` is unchanged. `run_one.py`, `jobq.py`, `zmat.py` and `cost.py` differ only as below. New scripts: `mkjobs.py` (job lists), `a0cost.py` (pure-compute table) and `crn.py` (same-host re-pairing after the mid-run container restart).

Venv: `python -m venv` + `pip install jax==0.12.1 jaxlib==0.12.1 numpy dm-haiku optax distrax gymnax`.

The smoke test used R36_K=40 with 2 seeds on Catch for each arm.

```diff
--- R35/run_one.py
+++ run_one.py
-(inner_steps=400, batch=32, horizon=20), KEY_EMA=True, ITER_READS=1 (as final_bench / R31)."""
+(inner_steps=int(os.environ.get("R36_K", "400")), batch=32, horizon=20), KEY_EMA=True, ITER_READS=1 (as final_bench / R31)."""
-res = suite.run_bench_seeds(env, artifact=f"artifacts/nanodisco_rule_{art}.pkl", seeds=seeds, inner_steps=400,
+res = suite.run_bench_seeds(env, artifact=f"artifacts/nanodisco_rule_{art}.pkl", seeds=seeds, inner_steps=int(os.environ.get("R36_K", "400")),
-                                                "ND_CE_RECENTER", "ND_CE_EVICT", "ND_CE_ALPHA", "ND_CE_DIAG")},
+                                                "ND_CE_RECENTER", "ND_CE_EVICT", "ND_CE_ALPHA", "ND_CE_DIAG",
+                                                "ND_CE_WARM", "ND_CE_SWEEPS", "ND_CE_FAST")},
--- R35/jobq.py
+++ jobq.py
-PY = os.path.join(os.path.dirname(D), "venv/bin/python")
+PY = os.environ.get("R36_PY", "<scratch venv>/bin/python")
--- R35/zmat.py
+++ zmat.py
-arms = ["ce64", "ex64", "orc64", "rec64", "ex96s10", "ce256", "orc256"]
+import os
+arms = os.environ.get("R36_ARMS", "ce64 ex128w2 ex256w2 ex256w5 orc256 ce64w2").split()
-for base, lst in (("off", arms), ("ce64", arms[1:])):
+for base, lst in (("off", arms), ("ce64", [a for a in arms if a != "ce64"])):
--- R35/cost.py
+++ cost.py
-arms = ["off", "ce64", "ex64", "orc64", "rec64", "ex96s10", "ce256", "orc256"]
+arms = os.environ.get("R36_ARMS", "off ce64 ex128w2 ex256w2 ex256w5 orc256 ce64w2").split()
```

The MinAtar vs bsuite/misc subgroup z for the original-host arms came from the same bootstrap code inline, with `A.main("v2","ce64",[arm])` and groups `ENVS[:5]` / `ENVS[5:]`.
