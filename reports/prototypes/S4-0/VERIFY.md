# S4-0: exact CMA-state checkpoint/resume + host-only per-generation instruments

The patch is `patch.diff`, written as `git diff base-P1a`, so it applies on top of HEAD 9d056a9 + P1a. `git apply --check` passes on a fresh HEAD+P1a tree. It touches one file, `nanodisco/discovery/blackbox_groups.py`, with +206/-12 lines. Nothing under /home/user/nanodisco was modified.

## What changed (line numbers are in the patched file)

| where | change |
|---|---|
| `:37` | New kwargs `resume_state=None, save_cma_state=False, diag=False`. |
| `:61-84` | Doc comment covering the semantics of the three kwargs. |
| `:215`, `:238-239` | `one_fitness(..., return_vals=False)`. The default returns exactly the old expression, so the trace is identical. |
| `:249-262`, `:264` | `popfitness_rep`. It is jitted only when `diag=True`. It returns `(fits, curves[pop, scen, K])`. |
| `:433-441` | `_eval_terms(..., rep=False)`. With `rep=True` the group terms call `popfitness_rep`. |
| `:503-523` | `_curve_fit`: a float64 host twin of the fitness curve aggregate. `full_popfitness_rep` returns the identical fits and stashes term fits and replicates. |
| `:548-584` | `gen0`, and `t_lim0 = t0`. The `resume_state` branch restores mean, C, sigma, ps, pc, `rng.bit_generator.state`, gen, adv_ema, adv_initialized, best, bestmean, hist, center_fg and t_elapsed, and skips the initial validation eval. The old `if log or adversarial:` becomes `elif` and is unchanged when `resume_state is None`. |
| `:586-604` | `cma_state()` and `snapshot()`. `snapshot` adds `"cma_state"` only if `save_cma_state=True`. The state also carries D/pop/seed and, under diag, `diag_tail`. |
| `:607-688` | Diagnostics: `_rel`, `_ridge`, `_cos`, `diag_record` and `diag_stack`. All are host-only: they read optimizer state and never mutate it or touch `rng`. |
| `:690-692` | `for gen in range(gen0, iters)`. Under diag it records `ps_prev` and `sigma_prev`. |
| `:706` | `full_popfitness_rep if diag else full_popfitness`. |
| `:729`, `:733-734` | `next_gen = gen + 1`, the next generation index used in the checkpoint. `diag_record` is called after the trace. |
| `:744` | `time_limit` is checked against `t_lim0`, which equals `t0` when not resuming, so the legacy run is identical. On resume `time_limit` is a per-invocation budget, while `t0`, trace `"t"` and `info["seconds"]` stay cumulative. |
| `:747-751` | `info["diag"]` is set only when diag is on. |

### Flags and defaults
- `save_cma_state=False`: the snapshot is unchanged. Turning it on adds `snap["cma_state"]`, about 0.55 MB of C at D=262 (not measured separately). The trajectory is unchanged either way, so it is safe to turn on in wave presets. I left it off only because of the rule that defaults must be bit-for-bit.
- `resume_state=None`: accepts a snapshot dict, or its `"cma_state"`. It raises if the snapshot has no cma_state or if D differs. The resume run's own `iters` is the total generation count, so the loop runs `range(gen0, iters)`.
- `diag=False`: no new programs and no output changes. On, it does the following each generation:
  - writes `out_path + ".diag.npz"` (or `".diag.gNNNN.npz"` for a segment resumed at gen NNNN, so earlier segments are never overwritten);
  - returns the same data in `info["diag"]`;
  - prints one `diag gen` line if `log` is on.

### Diag record (one row per generation; keys)
- **Evaluation database:**
  - `x` (pop, D), as the float32 the programs saw;
  - `fits` and `term_fits` (nterms, pop);
  - `reps` (ngroups, pop, scen): per-replicate fitness, recomputed host-side from the curves;
  - `w`;
  - `gen`, `rotate`, `seed`, `group_env_seed`, `group_rng_seed`, `catch_seed`.
- **Reliability:** `sig_e2_t`, `sig_s2_t`, `r2_t`, `rho_t` and `splithalf_t` per group term.
  - Method: two-way ANOVA without replication; the replicate main effect, i.e. the CRN common mode, is removed. Then r²=σe²/σs² and ρ=n/(n+r²). `splithalf_t` is the Spearman-Brown corrected split-half.
  - `rho` is the combined index across members. It uses group-replicate noise only, so it is an upper bound when catch/pixel terms are present, because those terms have no replicate axis.
  - `rho_groups` is the reliability of the MDP-group part of the index.
  - `lam_rho_over_D = pop*rho/D`.
- **Step size:**
  - `C_minus_I_fro`, `sigma`, `sigma_prev`, `ps_over_chiN`;
  - `sigma_null`: the unconditional null-CSA path from σ0=0.08 and ps=0, using E‖ps‖≈chiN·sqrt(1-(1-cs)^(2(g+1)));
  - `sigma_null_1step`: the one-step prediction under random selection, given the previous ps.
- **Ridge diagnostic:** dual-form ridge over the last 3 generations' (y, within-gen z-scored fits), with λ = mean‖y‖² ≈ D.
  - `ridge_norm`;
  - `ridge_splithalf_cos`: even vs odd rows;
  - `ridge_step_cos`: the cosine against the actual step yw;
  - `ridge_rows`;
  - `t_gen`.
- The 3-generation tail is carried in `cma_state["diag_tail"]`, so a resumed diag run continues exactly.

### A finding behind the diag design
The first implementation returned per-scenario fitness `(pop, scen)` next to the in-jit mean, as S2 infra item 3 proposes. That changed the fits by 1 ulp on CPU, in gens 1-2, with maxabs 5.96e-8: once the per-scenario value becomes a program output, XLA fuses differently (FMA contraction). The trajectory happened not to move here, but it would in general. The fix is to output the raw validation curve `vals` (pop, scen, K) instead. That is the inner `scan`'s stacked output, which the program materializes anyway, so the fused fitness/mean arithmetic is untouched. Per-replicate fitness is then recomputed on the host in float64; it differs from the in-jit term means by ≤7e-8.

**This matters for S2 item 3, S3 and S8:** returning per-replicate fitness from the training program is not bitwise. Returning the curves is.

## Flag-off bitwise evidence

Harness:
- `s4_0_run.py` performs one tiny `cma_refine_groups` run and records the trace (`trace=[]`), the final `rule` and `best_rule` and `hist`/`best`. Shape: pop 6, scen 2, B 8, K 10, slots 64, 3 groups + catch, adversarial=True, log=True, seed 1313, round11 rule flags, starting from round10_wave best_rule.
- `s4_0_compare.py` compares as raw bytes, including dtype and shape: per-gen `mean/sigma/fits/w/center/center_fg/elite`, every leaf of `rule` and `best_rule`, `hist` and `best`, plus (with `--diag`) all 29 diag record keys except `t_gen`.
- `run_all.sh REF_TREE NEW_TREE OUTDIR` runs the full suite. Every run is a separate process, run with `nice -n 10`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.1` and `JAX_PLATFORMS=cpu`. The resumes load the pickled snapshot from disk.

Command (REF = `git archive base-P1a`, i.e. HEAD+P1a; NEW = the patched scratch tree):
```
bash patches/S4-0/run_all.sh forge/S4-0/base forge/S4-0/tree forge/S4-0/final
```
Output (final code, full log in `forge/S4-0/suite.log`):
```
== flag-off (no new kwargs) vs HEAD+P1a
gens 6 rule leaves 41 final sigma 0.07608309458906554 best -0.8917922675609589
BITWISE_IDENTICAL
== flag-off (explicit default kwargs) vs HEAD+P1a
BITWISE_IDENTICAL
== save_cma_state+diag on vs HEAD+P1a
BITWISE_IDENTICAL
== run(3)->snapshot->resume->run(3) vs run(6)
BITWISE_IDENTICAL
== diag: run(3)->resume->run(3) vs diag run(6) (incl. diag records)
diag keys compared 29
BITWISE_IDENTICAL
== time_limit stop + resume vs run(6)
BITWISE_IDENTICAL
t1 gens: gens 1          (time_limit=1 s stopped after gen 0; resume ran gens 1..5)
```
Each block printed the same summary line (`gens 6 … best -0.8917922675609589`).

## Flag-on functional evidence
- **Resume is exact.** All of these are bitwise equal to a straight 6-gen run: 3 + resume 3 across processes via the pickle on disk; time-limit stop after gen 0 + resume 5; and the same with diag on, including the diag records and the ridge tail.
- **The checkpoint is self-describing.** `cma_state` keys: C, D, adv_ema, adv_initialized, best, bestmean, center_fg, gen (=3 after 3 gens), hist, mean, pc, pop, ps, rng, seed, sigma, t_elapsed. C is 549,152 B.
- **Diag sanity at the toy shape** (`final/diag6.ckpt.diag.npz`):
  - `fits == Σ w·term_fits` to 5.9e-8, and `mean(reps) == term_fits[groups]` to 7.2e-8.
  - `sigma` vs `sigma_null` is 0.07608 vs 0.07619 at gen 5, i.e. the sigma path is indistinguishable from the null-selection drift. That fits G1/csa_null.py.
  - `C_minus_I_fro` grows 5e-4 → 4e-3 over 6 gens, the inert C predicted by G1.
  - `ridge_splithalf_cos` stays in -0.08..0.02. At 18 rows vs D=262 the gradient is not estimable, which is the futility signal this diagnostic exists to show.
  - The toy `rho_t` values are noisy: some are negative, which an unbiased estimator can produce at n=2 and pop=6. `rho` ≈ 0.99 is the catch-dominated upper bound; `rho_groups` is in -1.3..0.4.
  - Log line example: `diag gen 2 rho 0.999 rho_grp 0.232 lrho/D 0.0229 r2_t [2.03 inf 2.39] ridge_shcos -0.08 sigma/null 1.0 |C-I| 0.00162`.

## CPU cost
Steady-state s/gen, gens 1-5 medians, in the final suite run on the shared 4-vCPU box:

| run | s/gen |
|---|---|
| ref HEAD+P1a | 4.46 |
| flag-off | 3.48 |
| flag-off, explicit kwargs | 3.82 |
| save_cma_state + diag | 3.76 |

The spread between identical programs is ±20%, so there is no measurable delta at this precision.
- Flag-off runs the same programs, so there is zero added cost by construction.
- Diag adds the curve output (pop·scen·K floats per group, a few KB), about 1 ms of host linear algebra (eigh is already paid; the ridge is ≤3λ×3λ), and an `np.savez` of the cumulative record each generation.
  - At production shapes (λ24, D262, K150, 7 groups) the npz grows by about 30 KB per generation.
  - At λ144 it grows by about 170 KB per generation (x float32), so a 100-gen file is about 17 MB, rewritten each generation.
- The compile count is unchanged: diag replaces the training population program with its twin, which is compiled instead of, not in addition to, the original. Only `batch_val_evals=True` still compiles the original population program for val pairs, as before.
- I did not measure a T4 s/gen; the spec's perf gate is "unchanged within 1%".

## Known risks
- **GPU bitwise of diag mode is unverified.** It is bitwise on CPU. On GPU, adding the curve output could in principle change buffer assignment or fusion; I expect no change because it is an existing scan output, but it needs a 2-gen T4 check with `s4_0_compare.py`. Checkpoint/resume itself does not change any program and is exact on any backend: it is pure host state, plus deterministic env/rng construction from `gen`.
- **Resume does not check config.** Only D is checked. Resuming with a different seed, groups, pop or rotate_every silently gives a different, though still valid, continuation. For branching, change pop or σ deliberately.
- **`time_limit` changes meaning only on resume** (per-invocation). `info["seconds"]` and trace `"t"` include the time before the resume.
- **Diag file naming:** a resumed segment writes `.diag.gNNNN.npz`. Consumers concatenate the segments by `gen`.
- **Catch/pixel terms** have no replicate axis, so they get no per-term reliability, and `rho` (combined) is an upper bound. Use `rho_groups` for MDP-only reasoning, or wait for S2-C's catch seed axis.
- **The `sigma_null` closed form assumes σ0=0.08 and ps=0 at gen 0.** That matches the code; a future `sigma0` kwarg (S4-A) must feed in here.
- **Not yet stored:** the spec's per-term per-replicate *env seed* row is represented by the generation's seed scheme (`group_env_seed`, `group_rng_seed`, `catch_seed`), not by per-scenario keys. Scenario i's rngs are row i of `split(PRNGKey(group_rng_seed), (scen, K, T))`.
- **Port pending:** the sibling CMAs in `blackbox_cma.py` and `blackbox_catchfocus.py` are not ported.

## Files
- `patches/S4-0/patch.diff`: the diff vs HEAD+P1a.
- `patches/S4-0/s4_0_run.py`, `s4_0_compare.py`, `run_all.sh`: the harness.
- Scratch outputs are in `forge/S4-0/final/` (pkl, ckpt, diag npz, logs) and `forge/S4-0/suite.log`.
- The scratch tree is `forge/S4-0/tree`, with a local commit and tag `base-P1a`; nothing was pushed.

## Verifier (independent re-check, 2026-12-14)

**Verdict: ship.** The patch is unchanged. `patches/S4-0-verify/patch.diff` is byte-identical to `patches/S4-0/patch.diff` (`cmp` passes).

**Setup**
- Two fresh copies of /home/user/nanodisco were made in `forge/S4-0-verify/`.
- In both: `git apply patches/P1a/patch.diff`, then a local commit `base-P1a` (`bb87388`).
- `base` stays at HEAD+P1a. `tree` additionally has `git apply patches/S4-0/patch.diff`, which applied cleanly.
- The harness is my own (`patches/S4-0-verify/v_run.py`, `v_suite.sh`), plus `v_compare.py`. `v_compare.py` is the builder's raw-bytes comparer with one addition: it also reports snapshot key order.
- Every run is a separate process with `nice -n 10`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.1` and `JAX_PLATFORMS=cpu`. The shape is B 8, K 10, slots 64, scen 2.
- Two configs, both different from the builder's:

| config | settings |
|---|---|
| **A** | adversarial + include_catch, **seed 4242**, groups `allg[1:3]` + catch, **pop 5**, **rotate_every 1**, **batch_val_evals=True**, log on |
| **B** | non-adversarial, no catch, **seed 99**, 3 groups, pop 6, **rotate_every 2**, **exact_engine=False**, **log off** (so the legacy run also skips the initial eval) |

Command: `patches/S4-0-verify/v_suite.sh forge/S4-0-verify/base forge/S4-0-verify/tree forge/S4-0-verify/out`. The log is `patches/S4-0-verify/suite.log`.

The first pass hit a full shared disk (0 MB free on `/`) during `B_t1`. I re-ran only `B_t1`/`B_t2`.

```
== A flag-off (no new kwargs) vs HEAD+P1a         -> BITWISE_IDENTICAL (gens 3, sigma 0.07793941357667379, best -1.024714191754659)
== A flag-off (explicit defaults) vs HEAD+P1a     -> BITWISE_IDENTICAL
== A save_cma_state+diag on vs HEAD+P1a           -> BITWISE_IDENTICAL (snapshot only gains trailing key 'cma_state')
== A run(1)->resume->run(2) vs HEAD+P1a run(3)    -> BITWISE_IDENTICAL
== A diag run(2)->resume->run(1) vs diag run(3)   -> BITWISE_IDENTICAL, diag keys compared 29
== B flag-off vs HEAD+P1a                         -> BITWISE_IDENTICAL (sigma 0.07788184569770897, best -0.6604057947794596)
== B save_cma_state+diag on vs HEAD+P1a           -> BITWISE_IDENTICAL
== B time_limit(0.001s) stop after gen 0 + resume -> BITWISE_IDENTICAL (B_t1 gens: 1; resume is mid rotation window)
```

Each comparison checks raw bytes, dtype and shape of the per-generation mean, sigma, fits, w, center, center_fg and elite. It also checks all 41 leaves and the treedef of `rule` and `best_rule`, plus `hist` and `best`.

**Line-by-line read with the flag off.** No leak found:
- Defaults are unchanged.
- `one_fitness(return_vals=False)` traces the same expression.
- `popfitness_rep` is jitted only under `diag`.
- `_eval_terms(rep=False)` goes through the old path.
- There are no new `np.random` or `jax.random` draws. `rng` is touched only on resume, where its state is assigned.
- `snapshot()` keeps the same dict keys in the same order, and `cma_state` is appended last, only when `save_cma_state` is on. No ravel_pytree input changed.
- No dtype changes.
- `t_lim0 == t0` in the legacy run.
- The only added work in the loop is `next_gen = gen + 1`.
- `ps_prev = ps` cannot alias a later in-place update, because `ps` is rebound, not mutated.
- `build_gen_envs`, `gen_catch_inputs` and `gen_pixel_inputs` are pure functions of `gen`, so resuming mid-window is exact.

**Flag-on behaviour against spec S4-0.** Plan items 1-4 are covered:
- `cma_state` with every listed field.
- `resume_state` restores everything, skips the initial eval and runs `range(gen0, iters)`.
- Per-term ANOVA and split-half r2_t/rho_t, λρ/D, ‖C−I‖_F, sigma, ridge over 3 generations with split-half cosine, and null-CSA sigma.
- An evaluation database of x, per-term and per-replicate fits, gen and env seeds.

The seed formulas in the diag rows match `build_gen_envs` and `gen_catch_inputs`.

Sanity checks on the npz files:

| check | A | B |
|---|---|---|
| `fits` − Σw·`term_fits` | ≤4.6e-8 | ≤2.0e-8 |
| mean(`reps`) − `term_fits`[groups] | ≤6.3e-8 | ≤6.9e-8 |

- `sigma` tracks `sigma_null` within 0.05%.
- ‖C−I‖ goes 5e-4 → 1.8e-3 over 3 gens.
- `ridge_splithalf_cos` is about 0.
- The spec's verification (6 straight vs 3+resume+3, and legacy with diag on bitwise) is reproduced on CPU at a second seed and config.

**Issues.** None blocks shipping:
1. `lam_rho_over_D` uses the combined `rho`. With catch on, catch inflates it: config A gives rho ≈ 0.997 while rho_groups is 0.41 / −0.29 / −11. S4-A's kill test, "λρ/D rises ≥1.5x", should therefore use `pop*rho_groups/D` on catch waves. Consider storing that as a separate key.
2. Resume validates only D. A different seed, groups or rotate_every continues silently. `cma_state` already stores `seed` and `pop`, so a one-line warning on mismatch would be cheap. Seed especially should probably raise.
3. The diag npz rewrites the whole cumulative record every generation, so I/O grows as O(G²): about 17 MB × 100 rewrites at λ144. This box's `/` was at 100% (93 MB free) during this verification, so keep diag outputs small and prune them.
4. Diag-mode bitwise is shown on CPU only; it needs a 2-gen T4 check. Checkpoint/resume is host-only and backend-independent.
5. `sigma_null` hardcodes σ0=0.08, which must follow S4-A's `sigma0`. Pixel input seeds and `chain_boost` are not stored in the DB rows, though both can be derived from `rotate`.
6. CPU cost was not re-measured. The flag-off path runs the same programs, plus one int assignment per generation.

Nothing under /home/user/nanodisco was modified, and no processes are left running.
