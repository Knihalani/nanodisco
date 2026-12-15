# Prototype patches (round 2, 2026-12-14)

These are prototype diffs produced by the throughput/discovery-quality analysis agents, collected and checked by the coordinating session. **None of them is applied to the code yet.** They are archived here so they outlive the scratch containers. The T4 confirmation run and the implementation phase consume them. Each one is checked against base commit `9d056a9` (the commit before this directory was added).

Unless noted otherwise, every patch keeps legacy defaults: new behaviour is behind kwargs, environment flags or new files, and the default path is bitwise identical to HEAD. Per-experiment reports are in `summaries/`, and `SHA256SUMS` lists the checksums of the patch files.

## Status legend
- **applied**: `git apply` (plain, no `--recount`) succeeds on `9d056a9`.
- **bitwise-verified**: the coordinator re-ran an exactness check locally, not just the sending agent.

## Index

| ID | What | Class | Status | Notes |
|---|---|---|---|---|
| P1a | Exact generation engine (`blackbox_cma` / `blackbox_groups`: `trace`, `exact_engine`, `batch_val_evals`) | exact | applied; agent-verified bitwise | Conflicts with LL2/P6_C12 in the drivers. |
| P1b | Objective fixes: `late_mode`, `term_norm`, `family_rotation`, `agent_init=per_scenario`, `adv_scale_invariant`; new `discovery/objective.py` | semantic (flag-gated) | applied; syntax OK | Current objective's test-retest rho is -0.013 ± 0.06; the recommended combo gives 0.269 ± 0.039. Conflicts with P2 (both add `family_rotation`). |
| P1c | K150, 5-group wave gate (fail-closed), plus a paired validation server | tooling | applied; sha matches sender (7bdd9b18…) | `bench/wave_gate.py`, `bench/validation_server.py`, `bench/gate_adopt.sh` (needs mode 755). |
| P2 | Fidelity reallocation (`train_scen_per_group`, `train_inner_steps`, successive halving with exact resume, `guard_every`) and `meta_train` `step_offset` / `total_steps` | semantic (flag-gated) | applied; sha matches sender (4f6b41e4…) | 9 scen × K100 gives about 1.25x selection gain at equal compute (low confidence). The tools `collect_curves.py` and `analyze.py` are for the T4 fidelity study. |
| P3 | Outer optimizers (RidgeTR, SNES, SepCMA, antithetic sampling, EvalDB) | semantic (opt-in) | applied; `bench/test_outer_opt.py` all pass | Not better than CMA at reduced scale. |
| P4 | Single shared read (RA1) and glue-byte cuts in `rule_episodic` | exact (flag) | applied | Conflicts with LL1. |
| P5 | Brax solver loop modes (`brax_fast.py`, `NANODISCO_BRAX_LS`), compile-once `cont_evaluate`, `NANODISCO_WIDE` | exact for `while` | applied | Pins mujoco==3.3.7 / mujoco-mjx==3.3.7. |
| P6 | Compile-once deploy suite (`nanodisco/suite.py`) and vmapped seeds | exact (default) / `ND_SUITE_FAST` (not exact) | applied; sha matches sender (df3e2cc3…) | 1.53–1.67x; 2.45x with 3 workers. |
| P7 | Native MinAtar (`minatar_fast.py`) and its check | exact vs the gymnax version used | files only | Production used gymnax 1.x; do NOT pin 0.0.9 (SpaceInvaders differs). |
| S4-0 | CMA checkpoint/resume (`save_cma_state`, `resume_state`) and per-generation diagnostics (`diag`: evaluation DB, per-term reliability, sigma vs null-CSA, ridge-gradient split-half) | exact (flag-off), host-only | builder + independent verifier bitwise vs HEAD+P1a; verdict **ship** | Resume checks only D. Diag npz rewrite is O(G²) I/O. Use pop·rho_groups/D on catch waves. |
| S2-C | Catch seed replicates (`catch_seeds`, `catch_val_seeds`, `catch_chunk`); replicate 0 is the legacy draw | exact (flag-off) | builder + verifier bitwise; verdict **ship with fixes** (diagnostic fix applied) | Toy-scale catch retest: 0.08 / 0.25 / 0.37 at 1 / 4 / 8 seeds. About +0.5% gen cost per replicate at production (extrapolated). |
| S3-2 | Lineage provenance: snapshot meta (`ND_SNAPSHOT_META`), `load_parent` refusing ungated/REJECT parents | exact (flag-off) | builder + verifier bitwise; verdict **ship with fixes** | Follow-ups: record sigma, resolved families, abspath; launchers must adopt `load_parent`. |
| T4P | `bench/t4_confirm.py`: one-shot T4 confirmation suite | tooling | applied; `--dry-run` OK (17 checks, about 89 T4-min) | Set `T4C_UNROLL_VALUES=1,4` and `T4C_DISCO_NEW_KW` after integration. |
| LL1 | `rule_episodic` hot path: WKQ, COLSCATTER, NOV, PROJ (`ND_*` flags) | exact | applied | +8–13% CPU. Conflicts with P4. |
| LL2 | Discrete inner loop, P1–P6 (env RNG hoist, validation hoist, GRU bwd broadcast, rollout unroll, eval_pg, drivers) plus optional fused-xgemm (rounding) | exact (P1–P6) | applied in sequence; coordinator `perf_gate --quality-only` PASS | −24.7% kernels. |
| LL3 | Outer loop. PATCH2 (C6): compile cache default-on plus latch reset, apply FIRST. PATCH1: reuse center eval for adversarial weights, async group dispatch, env cache per rotation. PATCH3: q_tables once, vectorized one-hot. PATCH4: parallel AOT prewarm (`ND_PREWARM_THREADS`). PATCH5: opt-in pop-2 center+elite (`ND_PAIR_EVAL`). | exact except PATCH5 (rounding) | applied 1→5 in sequence; **coordinator-verified bitwise** with PATCH5 off | Restart startup 158→47 s; cold 132→116 s; 0.926× s/gen on CPU. Overlaps LL5 C1/C2, so take one. Conflicts with LL5 C3 claim (LL3: closure arrays already lifted, so a no-op). |
| LL4 | Continuous system, steps 1–7 (A, BC, D, F, H, I, V) | A/F/V exact; others rounding | applied in sequence; coordinator gate PASS; cont_bptt meta-gradient check cos 1.0, rel 1e-7 | +8% (B32) / +14% (B128); −18% bytes. |
| LL5 | Discovery dispatch. A: rollout unroll=4. B: presample env noise (`mdps.make_env_step`). C1: reuse center validation for adversarial weights. C2: center+elite in one pop-2 call. C3: rule/agent as jit args (compile-cache hits across phases). | A/B/C1/C3 exact; C2 rounding-class | applied in sequence; **coordinator-verified bitwise** on a tiny adversarial CMA (`LL5/check_cma_bitwise.py`) | −46% kernels/gen (C1+C2); about −59% with A+B. A/B overlap LL2 P4/P1, so dedupe. Also: 21 wave scripts lack `compilecache.enable()`. |
| LL6 | exact_auc fitness (`ND_FITNESS`, `ND_CATCH_W`); B (stride) and C (latemin) are objective changes | A exact; B/C semantic | applied | Pair with the R10 per-group z-score. |

| B1 | Benchmark protocol A (opt-in: live envs, Neyman seeds, fresh CRN seed block per round, per-seed eval key, paired bootstrap table) + fixes: loud ERROR rows for unavailable envs, `run_bench` timer sync, `apply_artifact_arch` flag reset | default path exact | applied on ad7fa4c; legacy final_bench JSON byte-identical (agent); gen_final_table byte-identical on all 8 tags and CONTRAST_DIR-leak fix **coordinator-verified** (seq==fresh) | ×2.0 equal-power per R23; old timer inflated throughput ~2.8×. |

| LL7 | Continuous retrieval: C1 shared QK + written-row sim scatter + conf=1/Z (`ND_CONT_SHARED_QK`), C4 Z as ones-column of AV GEMM (`ND_CONT_ZCOL`) | rounding | applied on 9d056a9 in order; perf_gate continuous quality PASS with flags on and off (coordinator); agent: apply_rule VJP rel ≤6.8e-6 vs noise floor 6.0e-6 | −7.4% FLOPs, −8.4% (≈−12% corrected) bytes, −3 kernels per transition (T4 proxy); CPU neutral. Conflicts textually with LL4-V; rebase onto it. |
| M1 | Merged P1b objective fixes + P2 fidelity allocation (one `family_rotation`, shared `norm_combine`, `objective.py`, SH/segment path) | defaults exact; flags semantic | sha d2ad2012 MATCH after repairing one relay-flipped context line; applies on HEAD; **coordinator-verified bitwise with defaults** (tiny adversarial CMA sha f7e45a77); agent: every flag combo bitwise == the single patch | Supersedes applying P1b and P2 separately. Retest results pending in M1 final report. |

Still pending: an integrated exact-stack series. They will be added when they are verified.

## Suggested application order (exact first)
P1a → LL2 P1–P6 → LL1 1–4 → LL4 1–7 → P6 → P5 (`while` mode) → T4P → P1c → objective/allocation flags (P1b + P2, merged as M1) → S2-C / S4-0 / S3-2 (each applies alone on base+P1a; they conflict at the `cma_refine_groups` signature, so merge by hand) → LL6.
