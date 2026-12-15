# INT integrated stack: build log

- Tree: `INT/tree`. It is a `git clone --shared` of /home/user/nanodisco on branch `int`, based on 9d056a9. Scratch commits use the identity int <int@localhost>. Nothing was pushed, and /home/user/nanodisco was not touched.
- Series: `INT/series/0001..0019-*.patch` (git format-patch 9d056a9..HEAD). I checked it with `git am` on a fresh clone of 9d056a9: it applies cleanly and the result is the same tree object as INT/tree HEAD.
- Final HEAD: b2a6199 (after the review fixes were amended in; the pre-fix HEAD was 0f5e89d). Files touched: 19 commits, all under nanodisco/ and bench/. `bench/ppo_clean.py` and `nanodisco/backflip_env.py` were not touched.
- Tooling:
  - `INT/fingerprint.py`: the harness.
  - `INT/stack.py`: per-step apply, compile check, commit, fingerprint and compare.
  - `INT/state.json`: per-step results.
  - `INT/fp/<step>/`: md5s and npz files.
  - `INT/gates/*.log`: perf_gate output.

## Fingerprint harness (`fingerprint.py ROOT OUTDIR [--parts ..]`, `--compare A B`)

Each part runs in its own subprocess, with JAX_PLATFORMS=cpu and XLA_PYTHON_CLIENT_MEM_FRACTION=0.1. For every output array it records the md5 of the full float32 bytes. It also writes an npz with a strided subsample of each large array (at most 16384 elements; disk was tight). `--compare` reports bitwise status or the max-abs difference.

| part | workload |
|---|---|
| disc_v1 | `evaluate.eval_discovered` with the perf_gate default rule (nanodisco_rule_v1.pkl, 512 slots, module defaults). det/stoch/noisy × seeds 50001/50002, B16 K30. Records vals and the full final carry (params, Adam, memory, env). |
| disc_v10 | Production path: KEY_EMA=True, ITER_READS=1, v10 `apply_artifact_arch`, 1024 slots, fresh agent (fval_v4 recipe). det/stoch, B16 K30. Exercises WKQ and COLSCATTER at 1024 slots. |
| disc_v9 | Same recipe with v9 (nov_gain set). Exercises NOV_FROM_SIM. det/noisy. |
| pg | `eval_pg`, det/stoch, inner_steps 21. |
| groups | `cma_refine_groups` with adversarial=True on groups base16 and fewact, B8, scen 2, pop 4, K10, 2 generations. Records every population-program output (jax.jit is wrapped through a module proxy), plus hist/best and the final rule and best rule. |
| cma | `cma_refine` with mixed=True, B8, scen 2, pop 4, K10, 1 generation. Records pop fits, hist/best and the rule. |
| cont | `perf_gate.build_continuous` for cbandit and cmemory, B8, inner_steps 3, epochs 2. Records vals, losses and final agent/opt/memory. |
| phys | `contenvs` hopper, B4 T25, random actions, default solver. Records obs, reward and done. |

Determinism check: I ran the base tree twice in separate processes with 3–4 parallel jobs, and all 8 parts were bitwise identical.

## Per-commit results

Fingerprint comparisons are against the previous fingerprint of the same part. "bitwise" means every array's md5 is equal.

| # | commit | patch | files | class | fingerprint | conflicts |
|---|---|---|---|---|---|---|
| 1 | 31a90fa | L1 P1a | blackbox_cma.py, blackbox_groups.py | **rounding** (was exact; see review fix A). `exact_engine=False` is bitwise. | groups, cma bitwise (train_keys=None). Jit-call count in groups went 18→14, so E1 reuse is active. train_keys subset: popfits ≤6.4e-5 (see fix A). | none |
| 2 | 204ca1e | LL2 P1 C2 | perf_gate.py, evaluate.py, mdps.py, meta_train.py | exact | all 7 parts bitwise | none |
| 3 | d523736 | LL2 P2 C1 | agent.py, evaluate.py, mdp_validate.py | exact (NaN/inf-faithful after review fix B) | all 7 bitwise | none |
| 4 | 45c594c | LL2 P3 C3 | agent.py | exact | all 7 bitwise | none |
| 5 | 1d3f089 | LL2 P4 C7 | agent.py, meta_train.py | exact | all 7 bitwise | none |
| 6 | 9f669b8 | LL2 P5 C10a | evaluate.py | exact | all 7 bitwise (pg included) | none |
| 7 | b9228fe | LL2 P6 C12 | discovery/{bench, blackbox_catchfocus, blackbox_cma, blackbox_groups, oracle_bootstrap}.py | exact | all 7 bitwise | Expected to conflict with P1a, but `git apply` succeeded unchanged; hunk contexts only shifted. I checked the result by hand: in P1a's `one_fitness(headv, c, ...)` (cma) and `one_fitness(headv, c, ap, ...)` (groups), `env_step = mdps.Stepper(env)`, and `_soft_hard`/`_modal_returns` are built once per traced env outside the inner scan. That is P6's intent, so no manual edit was needed. |
| — | gate | after L2 | | | **perf_gate --quality-only: PASS** | |
| 8 | 0c39b86 | LL1 1_WKQ | rule_episodic.py | exact | disc_v1/v10/v9, groups, cma bitwise. disc_v10/v9 run with KEY_EMA on, so the WKQ branch is exercised. | none |
| 9 | 3af5ab2 | LL1 2_COLSCATTER | rule_episodic.py | rounding | See the curve/param table below; cma bitwise. | none |
| 10 | 74e0c57 | LL1 3_NOV | rule_episodic.py | rounding | Only disc_v9 changes: vals ≤6e-8, params ≤3e-7, max-abs 1.2e-6 on slot_val. All other parts bitwise, as expected since only the v9 lineage has nov_gain. | none |
| 11 | e0c4c15 | LL1 4_PROJ | rule_episodic.py | opt-in | Default path bitwise on all 5 parts. | none |
| — | gate | after L3 | | | **perf_gate --quality-only: PASS** | |
| 12 | 0a5c6f2 | LL4 1_A | rule_cont.py | exact | cont bitwise | none |
| 13 | 0ced123 | LL4 2_BC | agent_cont.py, cont_train.py, rule_cont.py | rounding | cont: vals ≤6e-8, losses ≤6e-8, params ≤2.1e-5 (cmemory gru_h.w) | none |
| 14 | a90641c | LL4 3_D | rule_cont.py | rounding | cont: vals ≤1.2e-7, losses ≤1.2e-7, params ≤7.9e-6 | none |
| 15 | 7824bbb | LL4 4_F | rule_cont.py | exact | cont bitwise | none |
| 16 | 8a95cc7 | LL4 5_H | cont_train.py | rounding | cont: vals/losses ≤1.2e-7, params ≤1.8e-5 | none |
| 17 | d1d7ee3 | LL4 6_I | cont_train.py | rounding | cont bitwise on this B8 workload. LL4 reported ≤1.2e-7 at B32. | none |
| 18 | f1eb003 | LL4 7_V | rule_cont.py | exact | cont bitwise | none |
| — | gate | after L4 | | | **perf_gate --quality-only: PASS; --only continuous: PASS** | |
| 19 | b2a6199 | L5 P5 | brax_fast.py (new), contenvs.py, bench/cont_{discovery,evaluate,physics_ab}.py | opt-in | phys and cont bitwise on the default path (see the P5 note below) | none |
| — | gate | after L5 (final) | | | **perf_gate --quality-only: PASS; --only continuous: PASS** | |

COLSCATTER (commit 9) curve and parameter differences:

| part | curves max-abs | params max-abs |
|---|---|---|
| disc_v1 | ≤3e-7, except noisy50001 final row (see suspicious item 2) | 5.2e-5 |
| disc_v10 | ≤6e-8 | 2.4e-6 |
| disc_v9 | ≤6e-8 | 2.4e-6 |
| groups | popfits ≤6e-8 | rule identical (the CMA trajectory is unchanged) |

Final full fingerprint at HEAD (`fp/99_final`):
- Against each part's latest per-step fingerprint, all 8 parts are bitwise. So parts that were not re-run on a given step really were unaffected by it.
- Against base:
  - bitwise: pg, cma, phys.
  - disc_v1: 3.7e-3 (the modal flip from COLSCATTER, see item 2).
  - disc_v10 and disc_v9: curves ≤6e-8.
  - groups: popfits ≤6e-8.
  - cont: vals ≤3.4e-13, losses ≤6e-8, params ≤1.1e-5.

Every patch was compile-checked (`py_compile` plus an import of evaluate, blackbox_groups and cont_train) before its commit. None needed `--recount` or a hand resolution.

## Review fixes (amended into the series, 2026-12-15)

The commits were amended with `git commit --fixup` (`amend!` for P1a, to relabel it) and `GIT_SEQUENCE_EDITOR=true git rebase -i --autosquash 9d056a9`. That is non-interactive; plain `--autosquash` without `-i` does nothing on git 2.43. Every later commit replayed without conflicts. The rebased tree is identical to the pre-rebase tree with the fixups on top, and every commit passes `py_compile`. All hashes in this file are post-fix. Old→new map: `review/fix/hashmap.txt`.

**A. P1a (31a90fa, was b30b1b5): reclassified exact → rounding; `exact_engine=False` made truly legacy.**
- Cause: with the engine on, the programs take the base rule, group agents, inner memory and P/Pc/core0 as jit arguments. The original code closed over them as compile-time constants, which XLA constant-folds. The result is bitwise when every head is trained (train_keys=None) and there is no core subspace. It is not bitwise when train_keys leaves some HEAD_KEYS untrained (overnight_wave N1-N5, constrained_wave) or when core_subspace_dim is used with train_keys=[]. Before this fix, `exact_engine=False` still passed consts as arguments, so it did not restore bitwise output.
- Fix:
  - `blackbox_groups._program(f, agent)`: with `exact_engine=False`, every population and single-member program (groups, catch, pixel) closes over `consts` and its agent, exactly as before P1a. Combined with the existing False behaviour (trainables-only head vector, no E1 reuse, one sync per term), this is the full legacy path.
  - `cma_refine` gets the same `exact_engine=True` kwarg. False means closure constants.
  - The default stays `exact_engine=True`, so production keeps the compile-cache benefit. The docstring and comment now state the rounding class.
- Verification (`review/groups_test.py`, groups base16+fewact, B8 scen2 pop4 K10, 2 generations, adversarial; `review/cmp.py`):

| workload | mode | vs base 9d056a9 |
|---|---|---|
| v10, train_keys=[pi_gain, assoc_temp, write_gate, assoc_decay] | legacy (`exact_engine=False`, ND_SIM_COLSCATTER=0 ND_NOV_FROM_SIM=0) | **bitwise** (popfits, hist, best, rule, best_rule); before the fix: 6.35e-5 |
| v10, train_keys=[], core_subspace_dim=8 | legacy, same flags | **bitwise**; before the fix: 5.96e-8 |
| same K4 subset | HEAD default (engine on, LL1 flags on) = **rounding gate** | popfits max-abs 6.35e-5 (rel 8.8e-5, inside the perf_gate tol rel 5e-3/abs 1e-3); hist, best, rule, best_rule identical |
| same G2 core subspace | HEAD default | popfits 5.96e-8 (rel 8.3e-8); hist, best and rules identical |
| cma_refine v9 rule, mixed, 2 iters (`review/fix/cma_test.py`) | engine on / legacy | both bitwise vs base |

  Outputs are in `review/fix/{fix_K4off,fix_G2ee,head_K4,head_G2,cma_*}.json`.
- Caveat: the K4 popfit drift (6e-5 on 1 of 16 members) is larger than float reassociation would usually give, because the inner-learning loop amplifies it. In these runs it did not change the CMA selection. Over long waves, trajectories with the engine on can diverge from old runs. Use `exact_engine=False` to reproduce old runs bitwise.

**B. LL2 P2 C1 (d523736, was 98c9662): `cell_zero_state` is now NaN/inf-faithful.**
- Problem: `hp = bh` equals `0 @ Wh + bh` only for finite Wh.
- Fix: `hp = broadcast(bh + sum(Wh * 0, axis=-2))`. This is a (H,3H) elementwise op plus a reduction, with no GEMM. A non-finite entry in a column of Wh makes that column NaN, exactly as the GEMM did. For finite Wh it adds ±0, so the output is unchanged.
- Verification:
  - `review/misc_test.py nanval` (v1 agent, stoch B4, gru_h.w[0,0]=NaN): 6/6 arrays bitwise vs base. Soft = NaN, hard = 0.3714, and modal returns match.
  - `review/fix/nanjit.py` (jitted; det and stoch; finite, NaN, +inf and -inf in different Wh columns): 24/24 bitwise vs base. XLA does not fold `x*0` for floats.

**Re-verification at the fixed HEAD b2a6199:**
- `fingerprint.py` → `fp/100_fixes`: all 8 parts are **bitwise** vs `fp/99_final` (the pre-fix HEAD). The default paths are unchanged.
- `perf_gate --quality-only`: **PASS** (`gates/FIX_gate.log`).
- `--quality-only --only continuous`: **PASS** (`gates/FIX_gate_cont.log`).
- `series/` was regenerated (0001..0019). `git am` on a fresh 9d056a9 clone gives the same tree object as `int`.
- `state.json` commit fields were remapped to the new hashes. Its per-step fingerprints are pre-fix, and they stay valid because the fixed HEAD is bitwise to the pre-fix HEAD on every part.
- PERF.md timings were measured on the pre-fix 0f5e89d. Neither fix touches a timed default path, except `cell_zero_state`, which gains a tiny (H,3H) op. They were not re-timed.

## Suspicious / notes

1. **Disk incident (not caused by this job).** At 22:22 UTC the root filesystem hit 100% (93 MB free). The cause was a 58.6 GB runaway background-task output file, `/tmp/claude-0/-home-user-nanodisco/6cabb158-.../tasks/b7yzo0abj.output`, containing repeated `rule_episodic.py apply_rule 287` lines. My first base run lost 3 parts to ENOSPC (silent 0-byte npz files). I did not delete that file. It had been freed by the time of step 04 (55 GB free). Because of this, the harness stores subsampled large arrays; md5s still cover the full arrays.
2. **COLSCATTER on disc_v1, noisy50001.** The final-row modal regret moves 3.0765→3.0801 (Δ3.7e-3, rel 1.2e-3). Modal regret is a greedy-argmax return, so it is discontinuous in the parameters, and a single greedy action flipped after rounding-level parameter drift (5e-5). Every other curve is ≤3e-7. This is within the perf_gate tolerance and the gate passed. Expect the same behaviour on longer evals.
3. **PROJ_READ footgun.** `ND_PROJ_READ` defaults to "1", but it only activates when memory is built with `initial_memory(..., proj_dim=R+2)`, where R is the pi_in hidden width (32 for v1/v10, so proj_dim=34). No production caller does this, so it is effectively opt-in, as intended.
   - A wrong proj_dim (I tried 10) is silently ignored: `slot_proj` stays 0.
   - With proj_dim=34 it is active (`slot_proj` is populated). Vals differ from off by 3e-8 (v1) and 0 (v10) at K20.
4. **P5 solver check needs a bigger workload.** The phys fingerprint (hopper B4 T25) does not tell solver modes apart: chunked:16 was also bitwise there. So I ran a separate halfcheetah B8 T60 check (`INT/phys_modes.py`): `original` == `while` bitwise, and `chunked:16` differs (obs max-abs 6.5, chaos-level). This confirms the monkeypatch is active and `while` is exact. The default path (env var unset, or `original`) is bitwise against base.
5. **LL1 flags.** ND_WK_FROM_QUERY, ND_SIM_COLSCATTER and ND_NOV_FROM_SIM are left ON, as in the patches. COLSCATTER and NOV are rounding-class and passed the gate.
6. **Coverage gaps.** These were only compile- and import-checked, not fingerprinted:
   - P6 edits to blackbox_catchfocus.py, discovery/bench.py and oracle_bootstrap.py (Stepper keeps the old call signature).
   - The catch and pixel terms of cma_refine_groups.
   - P1a `batch_val_evals=True` (off by default), and the qrefine/core-subspace consts paths.
   - eval_discovered_many.
   - The cont_bptt meta-gradient (the coordinator already verified LL4 at rel 1e-7).
   - The NANODISCO_WIDE and NANODISCO_COMPILE_ONCE paths. I read their default branches and they are unchanged.
7. **No timings.** This was quality-only work, on a shared 4-vCPU box at load 5–12.
8. **Nothing left running.** No background processes are running. The INT directory holds tree/, series/, fp/ (~98 MB, mostly per-step npz subsamples), gates/ and the small scripts.
