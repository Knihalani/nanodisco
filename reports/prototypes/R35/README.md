# R35 patch and scripts

R35 PATCH

Recommended opt-in variant: `ND_CE_DESC=exact`, with `oracle` as a prototype upper bound and `ND_CE_DIAG` for diagnostics. The default "key" path is unchanged.

Checks on this patch:
- Flag-off CMA sha: 0ce20b35… on clean HEAD and with this patch in this container. f7e45a77 does not reproduce in this environment at all; please re-run `python bench/check_cma_bitwise.py . /tmp/x.pkl` on the reference machine.
- `ND_CE_PLAN=1` with the default descriptor: curves bitwise equal to HEAD.
- `exact`: bitwise equal to the prototype measured in the main run.

Limitations:
- The meta_train hook assumes a key_src="obs" agent, i.e. key_obs takes raw observations; that is true for v2 and v11exp in suite/final_bench.
- `ND_CE_DESC` is read at import, like the other CE_* flags, and is not in `suite._arch_flags`. One value per process is safe.
- In the default key path, ND_CE_DIAG reports blocked=0. The R35 CE-64 "blocked" numbers came from the full prototype's generic path (`R35_full_prototype.diff`, which also has nophase, recenter, evict, sparse and fast). Both diffs are in /tmp/claude-0/s/669735458561/scratchpad/r35/.

(see the file in this directory)

## Measurement scripts (full text)

Job lines have the form `OUTNAME ENV ART NSEEDS VAR=VAL...`.
- Main run: `v2_<arm>_<env> <env> v2 16 <flags>`. The arms were `off`=ND_CE_PLAN=0, `ce64`=ND_CE_PLAN=1, `ex64`=+ND_CE_DESC=exact, `orc64`=+ND_CE_DESC=oracle, `rec64`=+ND_CE_RECENTER=1 (prototype only), `ex96s10`=+ND_CE_DESC=exact ND_CE_SLOTS=96 ND_CE_SWEEPS=10, `ce256`=+ND_CE_SLOTS=256, `orc256`=+ND_CE_DESC=oracle ND_CE_SLOTS=256.
- Diagnostics: `diag_<arm>_<env> <env> v2 2 ND_CE_DIAG=1 ...`.
- Pure-compute timing: `a0<rep>_<arm>_<env> <env> v2 4 ND_CE_ALPHA=0 ...`, run with NPAR=1.
- Run as `R35_TREE=<tree> python jobq.py jobs.txt 2`.

### run_one.py
(see the file in this directory)

### jobq.py
(see the file in this directory)

### analyze.py
(see the file in this directory)

### zmat.py (per-env z matrices)
(see the file in this directory)

### diagtab.py
(see the file in this directory)

### cost.py
(see the file in this directory)

Setup: a scratch venv with jax==0.12.1, jaxlib 0.12.1 CPU, numpy, gymnax, dm-haiku, optax and distrax. Runs used a frozen copy of the patched tree via R35_TREE. Nothing was committed or pushed, and no processes are left running.