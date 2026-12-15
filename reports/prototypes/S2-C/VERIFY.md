# S2-C: catch replicates (catch_seeds) and multi-seed catch validation (catch_val_seeds)

The patch is relative to HEAD 9d056a9 + P1a (scratch commit `base-P1a`, a8f92f8). File: `patches/S2-C/patch.diff`. It touches 1 file (+109/-7) and applies with `git apply --check` to a clean HEAD+P1a tree.

## What changed
All line numbers are in `nanodisco/discovery/blackbox_groups.py` after the patch.
- `:37`: new kwargs `catch_seeds=1, catch_val_seeds=1, catch_chunk=4`. The docstring comment is at `:61-68`.
- `:236-243`: `n_catch` and `n_catch_val`, plus a `_CatchReps` marker tuple `(n, caps_n, (init_esobs, rngs))` for multi-replicate inputs.
- `:308-337`, active only when `max(catch_seeds, catch_val_seeds) > 1`. The legacy `catch_one`, `catch_fns` and `make_catch_inputs` code is unchanged.
  - **Agent init replicates:** `caps_j = init_params(PRNGKey(300 + seed + 7919*j))`, stacked. j=0 is the legacy `cap` object.
  - **Env reset and rng replicates:** `make_catch_inputs_multi(sd, n)` stacks `make_catch_inputs(sd + 1_000_003*j)`. j=0 is the legacy seed.
  - **One program:** `catch_rep(headv, c, caps_n, init_esobs, rngs)` returns `(n,)`. It uses `jax.lax.map(..., batch_size=catch_chunk)`, i.e. vmap inside chunks with a sequential map over chunks. When `catch_chunk<=0` or `>=n`, it is a plain `vmap`.
  - `catch_popfitness_rep` vmaps over members and returns `(pop, n)`. Both are jitted, so there is no Python loop over seeds.
  - Val inputs use `make_catch_inputs_multi(7777, catch_val_seeds)`.
- `:418-428`: `gen_catch_inputs` is unchanged for n=1. For n>1 it uses `5000 + rotate*13` and caches the stacked inputs per rotation.
- `:446-475`: `_eval_terms` dispatches the replicate program for `_CatchReps` inputs. The host takes `np.mean(axis=-1)` in float64, then casts to float32. The per-replicate matrix is kept in `last_catch_reps`; for n=1 it is the legacy output with `[..., None]`, computed host-side only.
- `:477-488`: `split_half_rel` is the Spearman-Brown corrected split-half (even vs odd replicates) Spearman across members.
- `:583-585`: `snapshot()["config"]` records `catch_seeds`, `catch_val_seeds` and `catch_chunk` only when they differ from 1, so the default snapshot is unchanged.
- `:606, 618-627, 636-642`: the trace (when `trace` is given and `include_catch`) gets diagnostic keys `catch_reps (pop,n)`, `center_catch_reps (n,)` and `elite_catch_reps (n,)`. It gets `catch_rel` only when n>1. No existing trace key changes.
- `:650-652`: when `log` is on and n>1, a log line prints the split-half reliability and the replicate sd.

**Flags:** `catch_seeds=1`, `catch_val_seeds=1`, `catch_chunk=4`. Defaults are legacy and bitwise. The two seed counts are independent (for example, train n=1 with val n=16 works).

## Harness (all runs use nice -n 10, XLA_PYTHON_CLIENT_MEM_FRACTION=0.1)
`harness.py TREE OUT.pkl KWJSON iters pop ckpt` uses this toy setup:
- rule: round11 artifact (`checkpoints/round11_wave.pkl`) with KEY_EMA, ITER_READS=1 and CONTRAST_DIR;
- groups: base16 and fewact;
- shape: pop 6, scen 2, B 8, K 10, slots 64;
- flags: include_catch, adversarial, seed 7, `trace=[]`.

`compare.py A B` compares per-gen mean/sigma/fits/w/center/center_fg/elite as raw bytes (`tobytes()`), plus hist and best. The base tree is a `git worktree` of `base-P1a`.

## (a) Flag-off bitwise evidence
```
python harness.py forge/S2-C/base runs/base.pkl '{}' 3 6 $C
python harness.py forge/S2-C/tree runs/new_default.pkl '{}' 3 6 $C
python harness.py forge/S2-C/tree runs/new_n1.pkl '{"catch_seeds":1,"catch_val_seeds":1,"catch_chunk":4}' 3 6 $C
python compare.py runs/base.pkl runs/new_default.pkl   -> BITWISE IDENTICAL (3 gens, hist/best equal)
python compare.py runs/base.pkl runs/new_n1.pkl        -> BITWISE IDENTICAL
# batch2.sh: other legacy code paths
'{"batch_val_evals":true,"rotate_every":1}' base vs new  -> BITWISE IDENTICAL (3 gens, crosses 3 rotations)
'{"exact_engine":false}' base vs new (2 gens)            -> BITWISE IDENTICAL
bench/perf_gate.py --quality-only                         -> PERF_GATE verdict=PASS quality=ok
```
Center per gen in both the base run and the default run: `[-0.9632193247477212, -0.9738439520200093, -1.0273023843765259]`. Full outputs are in `batch2.log`.

## (b) Flag-on functional evidence (`analyze.py runs` -> `analyze1.txt`)
- **Replicate j=0 equals the legacy draw, bitwise.** The gen-0 population is identical across runs. Column 0 of `catch_reps` at n=4 and at n=16 is bitwise equal to the legacy single-seed catch values: `[-1.76752 -1.87653 -1.71835 -1.67258 -1.73842 -1.81988]`. The replicate means differ, as they should (fits maxabs diff 0.12).
  - This is stronger than the spec's "all seeds forced to legacy gives mean within 1e-6" check.
- **Val replicate j=0 equals legacy val, bitwise.** This was run with adversarial off, so the train path is unchanged. With `catch_val_seeds=4`, train fits and mean are bitwise identical to legacy for 3 gens, and the center and elite catch column 0 are bitwise equal to legacy. Example val replicates: `[-1.6384 -1.9148 -1.7977 -1.7531]`.
- **Chunking is exact.** `catch_chunk=2` (lax.map over 2 vmapped chunks) vs `catch_chunk=4` (one vmap) at n=4 gives bitwise identical catch_reps, fits and mean for 3 gens. The n=16 runs use the lax.map path (4 chunks of 4).
- **Test-retest on fixed candidate sets with fresh catch seeds** (`trt_harness.py` and `trt_analyze.py`, output in `trt_analyze.txt`).
  - **Setup:**
    - Each generation's 6 candidates are scored on 16 independent (agent init, reset, rng) replicates through the production `catch_seeds=16` path.
    - k-seed test-retest is the Spearman between the means of two DISJOINT random k-subsets, averaged over 1000 splits.
    - At the production sigma 0.08 the toy shape has essentially no catch signal: ICC(1) is about -0.02 and all rho are about 0, so the test cannot discriminate there (n16 run).
    - The test harness therefore scales the CMA normal draws by F (6/25/40; a test-only monkeypatch, production code untouched) to get candidate sets with real differences. That gives 11 sets and 66 candidates.
  - **Results:**

    | | 1 seed | 2 seeds | 4 seeds | 8 seeds |
    |---|---|---|---|---|
    | mean per-set Spearman | 0.078 | 0.154 | 0.250 | 0.365 |
    | pooled within-set-centred Spearman, 66 candidates | 0.109 (sd 0.14) | | 0.328 (sd 0.10) | |

  - **Sets with clear signal:**

    | set | 1 seed | 4 seeds | 8 seeds |
    |---|---|---|---|
    | F25 g1 | 0.286 | 0.626 | 0.740 |
    | F40 g1 | 0.246 | 0.587 | |
    | F6 g0 | 0.123 | 0.369 | 0.583 |

  - **Between-repeat variance of a fixed candidate's estimate**, averaged over all sets: 1 seed about 1.2e-2, 4-seed mean about 3e-3. The ratio is 3.0-5.9 per set (median about 3.7), as expected for 1/n.
  - **Interpretation:** at the toy shape the single-seed catch ICC is 0.03-0.26 where any signal exists, which matches R1's 0.064 order. Four seeds roughly triple the test-retest rank correlation.

## (c) CPU cost (tiny shape, steady state, mean of 4 gen deltas; `analyze1.txt`)

| config | s/gen | vs n=1 | catch share |
|---|---|---|---|
| no catch | 1.99 | | 0 |
| catch_seeds=1 (legacy) | 3.03 | 0 | 34% |
| catch_seeds=4 (val 1) | 3.90 | +29% | 49% |
| catch_seeds=16 (val 1) | 10.45 | +246% | 81% |
| catch_seeds=4, val 4 | 5.56 | +84% | 64% |
| catch_seeds=16, val 16 | 12.69 | +320% | 84% |

- **Compile:** gen-0 wall, which includes compile, goes from 54 s at n=1 to 56 s at n=4 train / 61 s at n=4 train+val, and to 64 s at n=16 train / 69 s at n=16 train+val. That is one extra replicate program for pop and one for single-member.
- **Why the toy shape overstates catch cost:**
  - The toy shape is catch-heavy. Catch keeps its fixed 80 inner steps x 8 env steps at B8 (about 5.1k transitions per member). The 2 MDP groups at K10/scen2 have only about 5.6k.
  - CPU gets nothing from vmap width, so replicate cost is close to linear, about 0.6 s per extra replicate at pop 6 here.
- **Production estimate (not measured here):** B24, K150, scen 6, 9 groups give about 3.5M MDP transitions per member vs 15.4k per catch replicate. A per-transition cost similar to the toy (measured here: catch about 1.1-1.2x per transition) gives about 0.5% per replicate. That puts catch_seeds=16 at about +7-8%/gen, and catch_val_seeds=16 adds a similar fraction on the 2 val evals. This is consistent with the spec's +6-10%. It needs a T4 measurement.

## Known risks
- **Production cost is unmeasured.** The CPU cost is linear in n. The +6-10% figure is extrapolated by transition count, not measured on T4. GPU lanes become pop x n x B; at n=16 and pop 24 that is 9216 lanes, more than the 2304 the spec budgeted at n=4. Use `catch_chunk` (default 4) to bound peak memory, and check peak memory on T4.
- **Shared probe keys.** The catch validation probe inside `catch_one` (32 greedy episodes on fixed `PRNGKey(999)`) is shared by all replicates, as in legacy. Replicates vary agent init, env reset and rollout rng, but not the probe. Probe noise is therefore common-mode across replicates (CRN). It is not averaged away.
- **New trace keys.** The trace gains diagnostic keys (`catch_reps`, `center_catch_reps`, `elite_catch_reps`) whenever `include_catch` is set, including at default. Existing keys and all returned values are bitwise unchanged. No in-repo code consumes the trace.
- **Test-retest evidence is toy-shape only.** It uses slots 64, B8 and widened candidate sets (F-scaled). At production sigma 0.08 on the toy shape there was no measurable catch signal, so the >=0.5 at n=16 target (spec (d)) still needs the production-shape pre-gate.
- **Odd counts.** `catch_seeds` that are not a multiple of `catch_chunk` rely on `lax.map(batch_size=...)` handling the remainder. Only n=4 (chunk 2 and 4) and n=16 (chunk 4) were run.
- **Timing noise.** The box was shared with other agents' harness runs (for example S3-2) during timing, so s/gen figures carry about ±15% noise (per-gen deltas are in `analyze1.txt`).

## Files
All in `/tmp/claude-0/s/156561199782/scratchpad/arch/patches/S2-C/`:
- `patch.diff`
- `harness.py`, `compare.py`, `analyze.py`
- `trt_harness.py`, `trt_analyze.py`
- `batch1.sh`, `batch2.sh` and their logs
- `analyze1.txt`, `trt_analyze.txt`

The scratch tree is at `forge/S2-C/tree` and the base worktree at `forge/S2-C/base`. Run pickles are in `forge/S2-C/runs`.

## Verifier (independent adversarial check, S2-C-verify)

**Verdict: ship with one small fix, already applied.** The flag-off path is bitwise identical to HEAD+P1a on a config different from the builder's. Forcing every replicate to the legacy seed reproduces the legacy trajectory bitwise at n=3 (lax.map remainder path) and at n=4 (vmap path). The one defect is diagnostic-only: `split_half_rel` returned Spearman-Brown values far below -1 for negative r. It is fixed in the final `patch.diff`.

### Setup
- Fresh copy: `cp -r /home/user/nanodisco`, then `git apply patches/P1a/patch.diff`, then `git commit -qam base-P1a` (tagged `base-P1a`), then `git apply patches/S2-C/patch.diff`. Applies cleanly.
- The run itself was done in `/dev/shm/s2cv/{tree_base,tree,tree_forced}` because the root disk was at 0 bytes free when the run started: another task's 58 GB `.output` file. The final tree is copied to `forge/S2-C-verify/tree`.
- All runs: `nice -n 10`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.1`, `JAX_PLATFORMS=cpu`, JAX 0.12.1.
- Harness `vharness.py` (my own, not the builder's): round11 rule with KEY_EMA, ITER_READS=1 and CONTRAST_DIR.
  - Config **c1** differs from the builder's:
    - groups **chainlike + manyact** (horizons 30/20; builder used base16 + fewact);
    - **seed 11**;
    - **families=None**;
    - **rotate_every=1**, so the catch inputs rotate every gen;
    - adversarial=True, include_catch=True, **log=True**, so stdout is compared too;
    - pop 6, scen 2, B 8, K 10, slots 64, 3 gens.
  - Config **c2** is c1 plus `batch_val_evals=True`.
- `vcompare.py` compares raw bytes (dtype + shape + `tobytes()`) of per-gen mean, sigma, fits, w, center, center_fg and elite. It also compares hist, best, every leaf of the snapshot `rule` and `best_rule` pytrees (with treedef), and the full log text with the elapsed value removed.
- `run_all.sh` runs the suite in 2 lanes.

### Flag-off bitwise evidence (`runs/compare_all.txt`)
```
A_base_c1 (HEAD+P1a)   vs B_patch_c1 (S2-C defaults)                                -> RESULT BITWISE IDENTICAL
A_base_c1              vs C_patch_c1_explicit (catch_seeds=1,catch_val_seeds=1,catch_chunk=7) -> RESULT BITWISE IDENTICAL
A_base_c1              vs B2_fixed_c1 (final patch with split-half fix, defaults)   -> RESULT BITWISE IDENTICAL
F_base_c2 (batch_val_evals) vs G_patch_c2 (defaults)                                -> RESULT BITWISE IDENTICAL
hist (all four pairs): [-1.1264294187227883, -1.1309711933135986, -1.046905775864919]
snapshot config identical: {'B': 8, 'K': 10, 'HID': 64, 'groups': ['chainlike', 'manyact']}
```
The rule and best_rule leaves match too, and so do the log lines (compile/initial/center/advw).

### Forced-seed equivalence: spec check (b), stronger than 1e-6
In `tree_forced`, a copy of the patched tree, `7919 * j` and `1_000_003 * j` become `0 * j`, so every replicate is the legacy draw. The mean of n identical float32 values computed in float64 is exact, so the whole trajectory must equal legacy bitwise.
```
A_base_c1 vs D_forced_c1_n3 (catch_seeds=3, catch_val_seeds=3, catch_chunk=2 -> lax.map with remainder chunk) -> only diff: log (extra "catch seeds" line), all arrays maxabs=0
F_base_c2 vs H_forced_c2_n4 (catch_seeds=4, catch_val_seeds=4, catch_chunk=4 -> plain vmap, batch_val_evals)  -> only diff: log, all arrays maxabs=0
```
This also closes a risk the builder left open: the `lax.map` remainder path (n not a multiple of catch_chunk) is exercised and is exact. On CPU, batching replicates with vmap or lax.map does not change float results at this shape.

### Flag-on functional evidence (`runs/func_E.txt`; E = catch_seeds=3, catch_val_seeds=2, catch_chunk=2)
- Shapes: `catch_reps` is (6, 3), `center_catch_reps` and `elite_catch_reps` are (2,). At default they are (6, 1) and (1,).
- Gen-0 column 0 is bitwise equal to the legacy single-seed catch (`True`). Columns 1 and 2 differ. The per-member replicate sd is 0.03-0.19, about the same size as the between-member spread, which is exactly the noise S2-C averages away.
- fits differ from legacy (maxabs 0.108). The snapshot config records `catch_seeds=3, catch_val_seeds=2, catch_chunk=2`.
- CRN holds: every member gets the same (caps_n, inputs). Val replicates use 7777 + 1_000_003*j. Train/val seed ranges do not collide; I checked 13r = 2777 + {-2..2} for integer rotation r.

### Diff review for flag-off leaks
- **New kwargs.** They are appended after `batch_val_evals`, so positional callers are unaffected. No existing default changed.
- **RNG.** With `n_cap = 1`, no extra `init_params` or `PRNGKey` is created. `make_catch_inputs` and `gen_catch_inputs` (n=1 branch) are byte-identical to legacy. The host `np.random.default_rng(123+seed)` stream is untouched.
- **Pytrees and dtypes.** No change to dicts that reach `ravel_pytree` (`consts`, head, base_rule). The catch term stays the float32 device output. `jax.device_get(list)` still returns a list, and only `out[ci]` is replaced, on the n>1 path.
- **Trace.** At default, the trace gains `catch_reps`, `center_catch_reps` and `elite_catch_reps` whenever `include_catch` is set. No caller in the repo consumes `trace` (grep: only `blackbox_groups.py`), so this is benign. Existing keys are unchanged.
- **Snapshot config.** It records the S2-C settings only when they are non-default. This deviates slightly from the spec's "record all", on purpose, to keep the default snapshot bitwise.

### Issue found and fixed (tiny; diagnostics only)
`split_half_rel` applied Spearman-Brown `2r/(1+r)` to any r > -1. For negative split-half r this diverges: run E logged `split-half rel -0.692, -1.889, -5.0`. Those numbers would mislead an S2-B `_h2` shrink or a reliability gate that reads `catch_rel`.

Fix in final `patch.diff`, `blackbox_groups.py:487-489`. The builder's original is kept as `patch.builder.diff` and `patches/S2-C/patch.builder.diff`:
```
-    return 2.0 * r / (1.0 + r) if r > -1.0 else float("nan")
+    return 2.0 * r / (1.0 + r) if r > 0.0 else r
```
- Run E reps now give `[-0.257, -0.486, -0.714]`.
- Synthetic check: signal plus 0.5 noise at 24x16 gives 0.981; pure noise gives 0.056.
- The function is only called when `catch_seeds > 1`. The flag-off re-run (B2) is bitwise identical, as shown above.
- `patches/S2-C/patch.diff` was overwritten with the fixed version. It is identical to `patches/S2-C-verify/patch.diff`.

### Remaining risks (not fixed)
- **Unequal halves for odd n.** For odd n, the even/odd halves have unequal sizes, so Spearman-Brown is slightly biased. Use even n (4/8/16).
- **Spec items not done.** (c) `cost_analysis()` flops and (d) the production-shape reliability pre-gate (>= 0.5 at n=16) were done neither by the builder nor by me. The cost estimate (+7-8% at n=16) is extrapolated, not measured, and T4 peak memory is unmeasured.
- **Bitwise holds only on CPU.** Forced-seed equality was shown on CPU. On a GPU, vmapping replicates may change fusion and rounding, so do not rely on bitwise n=1 equivalence of the n>1 code on T4. The n=1 path never enters it.
- **Timing noise.** My timings come from a box at load ~9 on 4 vCPU. c1: base 6.1 s/gen vs n=3/2 8.7 s/gen. They only roughly support the builder's cost table.
- The shared `PRNGKey(999)` catch probe across replicates is unchanged, as the builder noted.
