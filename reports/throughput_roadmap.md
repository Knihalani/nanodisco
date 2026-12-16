# NanoDisco throughput roadmap v2

**Date:** 2026-12-15
**Status:** v2. It incorporates the finals M1, N1, R26, R27 and E2E-4 (ledger 00:37–00:53, summaries/*) and R28 (§1.3, §3.7, §3.8). R29 (integrated search recipe × σ, hidim in fitness) is running; its result is due ≈03:30 UTC and goes to the throughput log.
**Supersedes:** reports/throughput_roadmap.md (v1). The running log stays in reports/throughput_log.md.

**Platform tags.** Every number carries one of these tags.
- **CPU**: measured on a 4-vCPU box with jax 0.12.1. Only quiet rounds are clean.
- **T4-proxy**: static HLO counts from `bench/perf_counts` (CPU fusion decisions). Not timed.
- **T4-model**: arithmetic or roofline estimate.
- **est.**: an estimate.
- **Nothing in this document was measured on a T4.** The only T4 data are historical logs of the original code (plateau ≈454k tps) [v1 §0].

Throughput is reported in **transitions/s (tps)**. Discovery cost is reported in s/gen; at fixed work per generation, −15% s/gen = 1.17x tps. "Evals per T4-hour" appears only as a derived planning metric.

**Source key.**
- [INT/BUILD], [INT/PERF]: reports/prototypes/INT.
- [Rn], [LLn], [Pn], [E2E-n], [S*], [B1], [C1cont], [T4P], [M1]: summaries/.
- [README]: the prototypes index.
- [ledger HH:MM]: the coordinator's session ledger.
- [L3]–[L6], [M:Gn], [B:..], [D:..], [critics]: the results/ digests.
- [v1]: the v1 roadmap.
- [chk]: `git apply --check` runs on a scratch INT clone (b2a6199) made by the section writers and the critic.

## Contents
1. Executive summary
2. Throughput: the exact/rounding stack and low-level work
3. Discovery efficiency: selection, objective, coverage, gates
4. Deploy benchmark and the continuous system
5. Implementation plan after 02:00 UTC
6. T4 confirmation checklist
7. Appendix: source conflicts and placeholders

---

## 1. Executive summary

### 1.1 Bottom line
- **The 10–100x is not in transitions/s.**
  - The integrated exact/rounding stack (INT, 19 commits) is built, gated and reviewed. On CPU it measures **perf_gate tps +8.3% (1.08x)** and **−15% s/gen** at a tiny config [INT/PERF].
  - On a T4 the path-X ceiling is **est. 1.25–1.5x** (hard ceiling ≈1.8x) [critics]. That is an estimate, not a measurement.
  - v1's "3–8x for the exact stack" has no measured support. Its largest item, the persistent megakernel, was never built [v1, L4].
- **The outer loop is net-negative on held-out data today.**
  - Across 32 audited waves, 3 were real: 12% of wave-hours. The median fresh-seed Δ is −5.3%, and 31 of 32 logs claimed a gain [R3b].
  - No reduced-scale end-to-end test has produced a pooled held-out K150 gain with CI > 0 [E2E-1, E2E-2, E2E-3, R24].
- **The large measured multiplier is in selection, at proxy scale.**
  - The P1b objective fix takes selection validity from ≈0 to **0.34 [.17, .46]** against a held-out reference, and retest from ≈0 to **0.22 [.08, .33]** (K61/B12) [M1].
  - Dropping catch from the ranking is ≥ keeping it [M1].
  - Converting this into held-out deployment gains is **not shown**.
- **The dominant transfer failure is coverage, not horizon.**
  - The hidim regression (−9 to −15%) is already visible at K50 [R27].
  - Larger σ buys trained-group gains, but they are cancelled on hidim [R26].
- **Gating is a safety device, not a quality lever.** Gated short waves vs one long wave: 1.07x (CI ≈0.7–1.35x). The 12.5% gate cost was not recovered at reduced scale [E2E-4].

### 1.2 What the throughput work bought (measured)

| Item | Result | Platform | Source |
|---|---|---|---|
| INT perf_gate tps | discrete **+8.3%** (paired 1.064–1.086); continuous **+8.3%** (1.018–1.130); quiet rounds | CPU | [INT/PERF] |
| INT kernels/step | discrete −24.6% (gate) / −25.6% (prod v10 B24); continuous bytes/transition −19%, FLOPs −6.8% | T4-proxy | [INT/PERF] |
| INT groups CMA | s/gen 0.48→0.41 (−15%) at pop 4/scen 1/K10/B8, untested at production shape; phase-2 compile −70% (21.3→6.3 s); cold compile +9% | CPU | [INT/PERF] |
| Outer loop per generation | INT already gives ≈54.6k→≈31k kernels/gen (−43%, derived). With `batch_val_evals` on (in INT, off, rounding): ≈22.4k (−59%). Outside INT: LL3 C6 cache (restart 158→47 s at the LL3 config), C2, C9, C10/C11 | T4-proxy (derived) / CPU | [LL5, P1a, LL3] |
| Deploy/env paths | suite compile-once 1.53–1.67x, 2.45x with 3 workers, 42/42 bitwise [P6]; MinAtar Freeway 1.69x CPU / 5.3x T4-model, bitwise vs gymnax 0.0.9 only [P7]; Brax `while` exact 1.29x physics (hopper ≈1.1x), `chunked` (rounding) E2E halfcheetah B512 3.20–3.45x, hopper 1.0–1.26x [P5] | CPU / T4-model | [P6, P7, P5] |
| fp16/bf16 | Storage is quality-neutral (ρ_sig 0.84) but 1.7x slower on CPU [R9]. N1 final (CPU emulation, 20 cells × 12 seeds, K150): every mode passes TOST at ±25% seed SD on final, curve and late regret. The modes are bf16/fp16 inputs with fp32 accumulation, fp16 accumulation, and fp16/bf16 slot storage. Paired divergence equals the 1e-4 rule-head chaos reference (RMS ratio 0.86–1.17, all CIs contain 1). Values fit fp16 with >300x headroom. **Recommended tier: fp16 inputs + fp32 accumulation (+ fp16 slot storage).** fp16 accumulation overshoots reads by 0.85%; bf16 has the weakest ranking agreement (ρ 0.37). Speed not measured. The patch is flag-gated: defaults bitwise (coordinator CMA sha f7e45a77), and it is hand-merged onto INT [N1] | CPU | [R9, ledger 23:47] |
| **End-to-end, original vs HEAD (log §34)** | inner loop 1.50–1.66x; discovery **1.78x s/gen** (fixed cost 67 s → 12 s warm, ≈70 s cold); deploy bench **2.2x**; final_validation **1.77x**; cont_evaluate (physics-bound) and cont_bptt (compile-bound) ≈1.0x. Quality equal within rounding-amplified noise | CPU | [§34] |
| Timer correction | The old `run_bench` tput was inflated ≈2.8x at the measured size (v10, Catch, 64k). It can be ≈10x on short runs. All historical `tput` fields are unreliable; `wall` is OK | CPU | [B1, R23] |

### 1.3 Central finding: what limits discovery (details in §3)
- **Legacy selection is noise.** Test-retest 0.04 [R1], −0.013 [P1b], −0.001 [M1]. Catch carries 94–100% of ranking variance [R1, R10, P1b]; the late-min term is a constant (3 confirmations) [R10, R18, P1b].
- **Winner's curse.** Logged vs fresh-seed Δ ρ −0.35 (n=32) [R3b]. Every 30–36-gen wave except polish (flat, n.s.) degraded [R11]. Fitness gains do not predict catch (ρ −0.70, n ≤ 7) [R11].
- **Proxy gains do not transfer.** +12–28% at K50 becomes −7 to −11% at held-out K150, like matched-norm random moves [E2E-1, E2E-2]. K150 training avoids that loss (b−a +11.0% [2.1, 22.6]) but no arm has a pooled held-out gain with CI > 0 [R24]. hidim regresses in every arm [E2E-1..3, R24, R26, R27].
- **Redesigned ES alone does not help:** B−A +0.5% [−2.1, 3.3] [E2E-2], −0.029 [−0.062, −0.002] [E2E-3]; more robust at 3x compute (+13.2% [+4.2, +25.1]) but still regressing [E2E-2].
- **Speed is worth ≈1.0–1.05x on the shipped outcome** (≈2–3% of the shipped-rule-vs-ceiling gap) [R19]. Neither head nor core raises held-out target correctness (0.625→0.64 [R22]; ≤0.677 [R25]). **R28: the ceiling is information of a specific kind.** No learned map of the rule's inputs exceeds ≈0.70 held-out acc*. Cheap one-step/MC add-ons give +0.005 (return-to-go, visit counts, reward history, tabular MC). Model-based multi-step information gives a large lift: oracle Q^π +0.14; certainty-equivalent Q* planned on each lane's own experience 0.782 (det 0.977). The R22/R25 teacher caps acc* at ≈0.81 [R28].

**Consequence.** Spend throughput on valid evaluation (fresh seeds, all groups, paired CRN) before more generations.

### 1.4 Ranked levers

| # | Lever | Expected multiplier (metric) | Confidence | Evidence |
|---|---|---|---|---|
| 1 | **Objective repair** (M1 combo + `include_catch=False`; catch on a ≥15-seed probe) — D1 | validity ≈0 → 0.34; b−a +0.27 [+0.11, +0.43]; gain ratio unbounded over ≈0 legacy | High on proxy; transfer not measured | [M1, P1b, R10, R17] |
| 2 | **Coverage + adversarial group weighting** (all groups incl. hidim in fitness; `adversarial=True`; plus the R27 per-group gate) — D2/D4 | hidim Δ: A−U −10.4 pp [hier −17.7, −4.4]; held-out s24a6 A−U −4.1 [−8.3, −1.2]; all-6 mean −3.6% vs +0.4% (U) at σ0 .15 / 15 gens [R32]. Coverage alone is refuted [R24, R29] | Medium. Even with A, hidim's CI is [−1, +14] and hidimlong regresses +11%, so keep the gate | [R32, R29, R27, R24] |
| 3 | **Fail-closed gate + lineage refusal** (P1c + S3-2) — D2 | ≈1.0–1.07x where long waves don't regress [E2E-4]; inferred ≈1.1–2x on audited waves [R3b, L digest] | Medium; R24 gate accuracy 0.80 vs reject-all 0.86 | [P1c, S3-2, R3b, R24, R27, E2E-4] |
| 4 | **Keep K150 training; no K50 proxy on trained groups only** — D3 | avoids −11% (b−a); cost 0 | Medium-high | [R24, E2E-1, E2E-2] |
| 5 | **Bench protocol A** (live envs, Neyman seeds, paired fresh seeds) | ×2.0 equal-power GPU time (model + CPU variance) | Medium-high | [R23, B1] |
| 6 | **INT stack + LL3 outer loop + compile cache everywhere** | 1.08x tps, −15% s/gen (CPU); est. 1.25–1.5x on T4 | High on correctness (exact/rounding gates); low on T4 size | [INT/PERF, INT/BUILD, LL3, LL5] |
| 7 | **Exact deploy/env paths** (P6, P5 `while`, P7) | suite 1.53–2.45x (CPU); Freeway 5.3x (T4-model) | High for P6/P5. P7 is bitwise vs gymnax 0.0.9 only; equivalence to production gymnax 1.x is not shown | [P6, P5, P7] |
| 8 | **Deploy-time best-of-N** (N full runs, pick by training reward) | P(success) MemoryChain ×1.9–2.0; SpaceInvaders ×1.65–2.2; UmbrellaChain ×1.7; Breakout mean ×2.3. Never worse than 1 run on 13 datasets with parallel compute; N lanes vmap ≈free on T4 | Medium (CPU); a deploy lever, not a discovery lever | [R7, R19] |
| 9 | **`core_subspace_dim=0`** for discovery | core-subspace waves −17 to −19% [R3b] (confounded with wave length); core_z hurts DAgger +0.132 [+0.017, +0.275]; CMA +0.05 n.s. [R25] | Medium-low | [R3b, R25] |
| 10 | **fp16 tensor-core retrieval** (fp16 in, fp32 acc) | per generation est. 1.14–1.29 [L4]; old-code T4 +7% [v1 B3] | Quality passes (N1 TOST, all modes); speed unmeasured, needs a hand-written CUDA kernel on the T4. Statistical class | [L4, R9, N1, T4P] |
| **R** | **Rule-architecture lever: CE planning over inferred states** (R30; landed as `ND_CE_PLAN`, opt-in, default α 3) — D10 | **Largest measured effect in the program.** On the 17-env deployment benchmark with no retraining: v2 z +0.60 [+0.37, +0.85], 14/0/3; v11exp +0.47 [+0.17, +0.77] [R31]. Synthetic held-out regret ×0.2–0.6 at α=3 [R30] | High for deployment (2 artifacts, 16 seeds, 17 envs). Discovery with CE on [R33]: rule discovered with CE vs without, −14.3 pp start regret all-7 [−17.0, −11.3]; ≈90% of that is CE bolted on afterwards (−13.1), co-adaptation −1.2 [−2.9, +1.0]. CE-trained rules need CE (+3.6 pp worse without it); CE-trained artifacts now switch it on themselves (log §33). Trained `ce_alpha` random-walks: do not train it raw. Cost: deploy +2–25% CPU, discovery ×1.24/gen. Slots saturate on pixels; 256 slots help Catch at 2× cost | [R28, R30, R31, R33] |

**Conditional (T4 A/B only):** `exact_auc` (17x vs soft-regret truth [R10], but validity vs modal held-out 0.41 vs production 0.74 [R21]; −15.2% CPU cost [LL6]; score on modal K150 regret); M1 e' (no catch + R1) 1.24x [0.65, 2.68] n.s. [M1]; Ridge-TR only if full-scale noise/signal ≤3x [P3, R4].

**Hold.** Continuous-system throughput (LL4, LL7, P5 `chunked`) until the mechanism produces net-improving rules [R20, C1cont] (§4b).

**Refuted; do not fund:** K50 screens/SH rungs on trained groups [R24, R27]; successive halving (R1 Q² 8–18x vs flat 39x [R1]; 0.90x [M1]); P2 allocation on the fixed objective (1.02x) and catch averaging (0.85x) [M1]; probes, control variates, dir_cos [R14, R15, R18, R21]; gradient-subspace optimizers, SNES/sepCMA [R4, R8, P3]; core fidelity [R25]; gated short waves as a *quality* lever [E2E-4]; spring backend (semantic) [R5]; megakernel/flash claims above ≈1.4x as facts [L4, L5].

**Composition (honest).** Measured: proxy selection validity 0 → 0.34 [M1]; tps 1.08x CPU [INT/PERF]. Not measured: anything on a T4. Not shown: conversion into held-out deployment gains (0 in E2E-1..4 and R24). Levers 1–4 overlap rather than multiply, and a gain ratio over a ≈0 baseline is not a multiplier on rankings per hour. No 10–100x claim on throughput or selection is supported today. The only effect of that order of magnitude is R28's: the rule is missing information. That points to changing the rule architecture, not to more speed.

---

## 2. Throughput: the exact/rounding stack and low-level work

**Ceiling.**
- Pure throughput levers are Amdahl-capped at ≈4x research cycles/week (3.2–5.4). Kernel levers in the 3–8x class translate into ≈2–2.9x [L3].
- CPU measurements under load cannot resolve changes below ≈1.3x [LL5].

### 2.1 INT: 19 commits, built, gated, reviewed, not yet on the branch
- The series is `reports/prototypes/INT/series/0001..0019`. It applies with `git am` on current HEAD; the code equals 9d056a9, because later commits touch only docs [ledger 00:09, chk].
- Expected subtrees after `git am`: `HEAD:nanodisco = 8b0f7a5b…`, `HEAD:bench = e275179e…`. Base: 9c0137a5… / f450c4cd… [chk].

| # | Layer | Content | Class | Fingerprint vs previous [INT/BUILD] |
|---|---|---|---|---|
| 1 | L1 P1a | engine: E1 center-fitness reuse, E2 consts as jit args, E2b superset head, one host sync; E3 `batch_val_evals` off | **rounding** (review fix A); `exact_engine=False` is a true legacy path | bitwise with train_keys=None; train_keys subsets: popfit ≤6.4e-5 |
| 2–7 | L2 LL2 | env-RNG hoist, validation hoist (NaN-faithful after fix B), GRU-bwd broadcast, `ND_ROLLOUT_UNROLL=4`, eval_pg, drivers | exact | bitwise per part |
| 8–11 | L3 LL1 | WKQ (exact); COLSCATTER (rounding); NOV (rounding, v9 only); PROJ (opt-in, inert in production) | mixed | curves ≤3e-7, params ≤5.2e-5 |
| 12–18 | L4 LL4 | continuous dataflow: A/F/V exact; BC/D/H/I rounding | mixed | cont vals ≤1.2e-7; meta-grad rel 1e-7, cos 1.0 |
| 19 | L5 P5 | `NANODISCO_BRAX_LS` (`while` exact, `chunked` rounding), `NANODISCO_WIDE`, compile-once cont_evaluate | opt-in | defaults bitwise |

- **INT is a mixed exact/rounding stack.** The rounding gate is perf_gate tolerance (rel 5e-3 / abs 1e-3) plus `check_cma_bitwise` hist Δ ≤ 1e-7.
- **Bitwise reproduction of old runs** needs `exact_engine=False ND_SIM_COLSCATTER=0 ND_NOV_FROM_SIM=0`, and gives up the −15% s/gen and the −70% phase-2 compile [INT/BUILD fix A, INT/PERF].
- **Catch term** (previously unfingerprinted): adversarial CMA with base16+fewact+catch.
  - With the two flags at 0: bitwise to base (sha f7e45a77).
  - With defaults: hist[0] Δ2.0e-8 and the same final rule [chk].

### 2.2 Verified patches not yet integrated
"On INT" is the result of `git apply --check` on the INT clone [chk]. LL5 A/B/C1/C3/D and LL3 C1/C3 are already in INT or subsumed by C6: drop them. LL3 PATCH5 = LL5 C2 = P1a E3 `batch_val_evals` (in INT, off; decide on the T4). LL7, LL6 A and C1cont: §4b and §1.4.

| ID | Content | Class | Gain | On INT | Action |
|---|---|---|---|---|---|
| **LL3 PATCH2 (C6)** | compile cache default-on (`ND_COMPILE_CACHE=0` opt-out) + latch reset | exact (coordinator-verified [ledger 22:50]) | restart 158→47 s (CPU, LL3 config); makes P1a's −70% automatic | clean | commit; hand-port the one `enable_if_unset()` line from PATCH1 |
| LL3 PATCH1 | C1/C3 (already in INT as P1a), C2 env cache per rotation | exact | ≈−0.16 s/gen at production shape | conflicts | re-port C2 only |
| LL3 PATCH3 | `q_tables` once, vectorised one-hot | exact | env build 1.37→1.25 s | clean | commit |
| LL3 PATCH4 | parallel AOT prewarm (`ND_PREWARM_THREADS`) | exact | cold start 132→114–118 s; offsets INT's +9% | needs C2 | re-port after C2 |
| **P1c** | `wave_gate.py`, `validation_server.py`, `gate_adopt.sh` (mode 755), round11 launcher edit | tooling | — | clean | commit (§3.6) |
| **S3-2** | snapshot meta + `load_parent` refusal | exact flag-off | — | **fails** (blackbox_groups) | rebase |
| **S4-0** | CMA resume + per-gen `diag` | exact flag-off, host-only | — | **fails** | rebase |
| **M1** | P1b + P2 merged objective/allocation | defaults exact; flags semantic | §3.3 | **fails** (blackbox_cma/groups; built before fix A and LL2 C12) | rebase |
| S2-C | catch seed replicates | exact flag-off | — | clean | defer: moot if catch leaves the ranking [M1] |
| P3 | RidgeTR/SNES/antithetic/EvalDB | semantic opt-in (only EvalDB/`db_path` is host-only logging) | ≈1.0x | **fails** | rebase only the EvalDB part |
| **B1** | protocol A (opt-in) + bug fixes + synced timer | default exact (sha 052c387c) | measurement fix | clean | commit before P6 |
| **P6** | compile-once suite | exact default; `ND_SUITE_FAST` not exact | 1.53–2.45x | clean alone; **conflicts with B1 in `pixelenvs.py`** | merge by hand after B1 |
| **T4P** | `bench/t4_confirm.py` (17 checks, ≈89 T4-min) | tooling | — | clean | commit |
| P4 | single shared read SR1 | rounding | HLO −16% FLOPs; CPU 1.05–1.15x | conflicts (LL1) | pick vs COLSCATTER on T4 |
| **N1** | reduced-precision retrieval emulation (`ND_RETR_DTYPE`, `ND_RETR_ACC`, `ND_SLOT_DTYPE`) | defaults exact; flags statistical | quality precondition only (no speed) | conflicts (COLSCATTER); **coordinator hand-merge `N1/N1_on_INT.diff` verified** (defaults bitwise vs INT, fp16 active on INT path) | commit after INT as an opt-in flag; T4 kernel later |
| P7 | native MinAtar | exact vs gymnax 0.0.9 | §1.2 | files apply | do **not** apply the gymnax==0.0.9 pin; pixel waves only |

### 2.3 Dedupe and the jit-args conflict
- Found three times each: adv-weights reuse (P1a E1 = LL3 C1 = LL5 C1); consts as jit args (P1a E2 = LL3 C7 = LL5 C3); center+elite pop-2 (P1a E3 = LL3 C4 = LL5 C2); compile cache (LL3 C6 = LL5 D).
- LL3 "C7 no-op" vs LL5 "20.8→7.8 s": JAX lifts large closed-over arrays to arguments but bakes small leaves (scalars, the train_keys head vector) into HLO. INT/PERF confirms: phase 2 21.3→6.3 s with 161 cache hits [P1a, INT/PERF]. Keep P1a E2.

### 2.4 Unbuilt kernel levers: claimed vs audited
- XLA refuses Triton/Pallas on sm_75. A fused kernel on the T4 means hand-written CUDA FFI (XL) [M:G, D:D2]. v1's "Pallas prototype passed" was interpret-mode only [v1 B2].

| Lever | Claimed | Best audited | Gate before building |
|---|---|---|---|
| Fused flash dual-read retrieval | v1 1.1–1.7x → round 2: 12–30x retrieval / 3–8x program | ≤1.4x per inner step; retrieval ≈32–52% of step time [L5]; per generation 1.09–1.25 [L4] | T4 retrieval share ≥40% [critics] |
| fp16 TC GEMMs | 1.5–2.5x | per generation 1.14–1.29 with TC, ≈1.03 without [L4]; old-code T4 +7% [v1 B3] | N1 final + K150 validation curves; statistical class |
| Persistent megakernel | 2–10x | path K 2.6–4.8x fp32 *only* with center/elite folded in [critics]; "not measured facts" [L4] | T4 profile; XL |
| XLA GPU flags | 1.0–1.5x | ≈1.0 at discovery, 1–1.1x at deploy batch [L4, M:G8] | run inside T4P |

Pure-JAX merged single-AV read (P4 family): rounding class, T4-model 1.05–1.07x [L5].

**Measured since (throughput_log §56–§61, T4):** the fused dual read was built as hand-written CUDA (mma.sync, NVRTC, through the jaxlib Triton FFI). Opt-in `ND_RETR_FUSED=dual`; `ND_RETR_WMMA_SPLIT=1` gives near-fp32 accuracy.
- The read itself: 4.0–4.7x XLA (split fp32), 5.5–6.8x (fp16).
- **Discovery: 20.1 → 11.1 s/gen at pop 8 (1.82x, interleaved same-session A/B), quality PASS.**
- At discovery's shape (Q=32, M=1024) the fp32 read is near the DRAM roofline (≈600 MB per call), so further gains need fewer bytes or reads, not kernel tuning.
- XLA GPU flags (command buffers, while-loop double buffering, cublasLt, latency-hiding scheduler) measured ≤1.0x at discovery.

### 2.5 Caveats
- **COLSCATTER can flip a greedy argmax.** disc_v1 modal regret Δ3.7e-3 [INT/BUILD item 2]; groups hist Δ5–7e-5 [INT/PERF]. Both are inside perf_gate tolerance. Expect more flips on long evaluations.
- **PROJ_READ footgun.** A wrong `proj_dim` is silently ignored, and no production caller passes it. LL1's +4% does not apply to production. T4P's default `T4C_PROJ_DIM=16` would time a no-op; use 34 [INT/BUILD item 3].
- **The proxy is not the T4.** perf_counts uses CPU fusion: it hides COLSCATTER's gain and understates LL7 C1. The fit5 model is biased +31–33% [L4].
- **CPU exactness is not GPU exactness.** GPU dot algorithms vary with batch. T4 run-to-run determinism is assumed, not shown [LL5, L6].
- **Unfingerprinted paths** [INT/BUILD item 6]: pixel term, `batch_val_evals=True`, `eval_discovered_many`, WIDE/COMPILE_ONCE. PERF timings predate fix B (one (H,3H) op, not re-timed).
- **Lost harnesses:** the LL7 VJP test and the LL3 harness. Re-create them before landing.

---

## 3. Discovery efficiency: selection, objective, coverage, gates

- **Metric:** fresh-seed, CRN-paired held-out gain over the wave's start rule at the deployment recipe (K150, B24, all groups incl. hidim/fewact), per T4-hour.
- All numbers are CPU at reduced scale unless marked [prod-logs].

### 3.1 Noise: why estimates ranged from "1.1x" to "random"
Implied noise/signal = (1−ρ)/ρ, from single-evaluation retest.

| Source | Config | Catch ranked? | Retest ρ | Noise/signal |
|---|---|---|---|---|
| R1 | round11 centre, production replica | yes | 0.04 [−0.10, 0.20] | 14x |
| P1b / M1 a | B12, 4 groups + catch, legacy | yes | −0.013 / −0.001 | ≫10x |
| R10 | round11 centre, MDP component only | no | −0.11 | no signal |
| R18 | v11exp, B8 scen6, 2 groups | no | 0.22 (σ .075); 0.69 (σ .25) | 3.5x / 0.45x |
| P2 | K61 analog | no | split-half 0.11–0.12 | 9–25 per scenario |
| P3 | B8 scen2 K40, 3 groups | no | – | 1.1–1.8x (upper bound) |
| R21 | B16 K100, σ .08 | no | 0.68 [0.45, 0.83] | 0.5x |
| M1 b | P1b combo, 4 groups + catch | yes (z-normed) | 0.22 [.08, .33] | ≈3.5x |

- **Raw catch makes the ranking random** [R1, P1b, R17].
- MDP-only configurations range from −0.11 near a local optimum [R10] to 0.2–0.7 elsewhere [R18, R9, R21]. P3's 1.1–1.8x is an MDP-only number.
- **σ and centre matter.** R26 reports that the centres random-walk in every arm (step cosines ≈0) and CSA barely moves σ.
- Production noise at full scale has never been measured. The instrumentation is S4-0 `diag` + P3 EvalDB (§3.8 D6).

### 3.2 Catch
- Catch carries 97% of between-candidate variance [R1] and 99.5–99.8% of the ranking [P1b]; fresh-seed catch Δ is null in 31/32 waves [R3b]; catch-targeted waves regressed native catch (−0.13, −0.09) [R17].
- **M1 final:** dropping catch (arm e) is ≥ b on every MDP metric (n.s.); averaging catch over 4 inputs lowers MDP validity (f−e −0.051) and selection gain (0.85x [0.34, 1.33]); the catch reference has no reliability (split-half −0.30 / +0.13) [M1]. R1's ×6.8 for 16 seeds is the reliability of the catch term itself, not MDP-selection validity [R1].
- **Fix, in order:** (1) `include_catch=False` in the ranking (round11_wave.py hard-codes True; passing it in `NANODISCO_FIDELITY` raises a duplicate-kwarg TypeError) [M1]; (2) track catch on a separate ≥15-seed probe or gate [R17, M1]; (3) catch replicates (S2-C) only if catch must stay ranked.

### 3.3 Objective bugs and M1

| Bug | Effect | Sources | Fix (flag-gated, defaults bitwise) |
|---|---|---|---|
| Dead late-min (`vals[-8:]` at stride 5 has 2 finite points; NaN fill −1) | 0.40 weight is a constant | P1b, R10, R18, E2E-2/3 | `late_mode="min"` |
| Family cycling `families[i % len]` | chain/chain_hard never sampled at scen 6; only det/stoch at scen 2 | R1, P1b, E2E-1..3, R24 | `family_rotation` |
| Single-seed catch validation (seed 7777) | best-tracking on noise | R1, S2-C | moot with catch out of the ranking |
| `zero_hidden_regret_soft_hard(stride=4)` | evaluates only s ≡ 0 mod 4 | R10 | not patched |

**M1 final** (6 replicates, held-out reference, K61/B12, 4 MDP groups + catch; reference caps validity at ≈0.76) [M1]:
- b (P1b combo) − a (legacy): retest +0.219 [+0.074, +0.336]; validity +0.273 [+0.113, +0.429]; production-like selection gain ≈5x (README ≈10x), unbounded because legacy ≈0.
- Most of the effect is z-norm plus not letting raw catch dominate: legacy-late+z alone reaches validity 0.33 (P1b's cross-config −0.15 → +0.55 is likewise z-norm alone) [M1, P1b].
- P2 allocation adds nothing on top: R1 1.02x [0.36, 1.68]; SH 0.90x [0.31, 1.44] and ≈17.6 GB host RAM.
- **Recommended:** `NANODISCO_FIDELITY='{"late_mode":"min","term_norm":"z","family_rotation":true,"agent_init":"per_scenario","adv_scale_invariant":true}'` + `include_catch=False`. Library defaults stay legacy; enabling in production launchers is a semantic change and an owner decision. Proxy→deployment agreement was **not** measured [M1].
- **Hazard:** M1's round11_wave.py comment shows an `sh_schedule` example with a K50 first rung; remove it when rebasing.

### 3.4 Winner's curse and the wave audit
- Logged vs fresh-seed Δ: ρ −0.14 (n=7) [R11], −0.35 (n=32) [R3b]; "claim > null95" has precision 0.12 [R3b]. Regressions accrue within waves (round9 −11% → −17%, coresub −11% → −19%) and were chained (round10 on round9) [R3b, R3].
- The objective is valid on fresh CRN seeds (ρ 0.9/1.0 vs fval regret), weak on hidim (0.6), blind to chain/catch [R11]. Audit magnitudes differ (round10 +13.1% [R11] vs +3.1% n.s. [R3b]); signs mostly agree.

### 3.5 Transfer: coverage first, horizon second

| Test | Proxy result | Deployment result |
|---|---|---|
| E2E-1 (K50/B8, 3 groups) | A +27.8%, B +11.9% [7.5, 16.1] | A −11.1% [−21.2, −3.0], B −7.4%; random moves −9.8 / −5.1% |
| E2E-2 | A +19.0%, B +19.9% | A −10.0%, B −9.5%; B−A +0.5% [−2.1, 3.3] |
| E2E-3 | in-distribution +4–5% | OOD −12 to −20%, hidim-driven; B−A −0.029 [−0.062, −0.002] |
| R24 (K-schedule arms) | a: K50 +17 to +30% | b−null_b +9.1% [4.3, 13.8]; c +5.7% [1.5, 10.4]; d +7.1% [1.6, 12.2]; a +3.3% [−2.3, 8.4] (trained groups). Pooled: a −16.3%, b −5.3%; b−a +11.0% [2.1, 22.6] (winsorized +7.2% [2.4, 12.3]). No pooled CI > 0 |
| R27 (8-gen drifts, B24) | late G3: K50 +8.2% → K150 +3.0% | late G5 K150 −0.8% [−4.8, 2.7]; hidim −15.3% [−25.5, −6.9] at K50 |
| R26 (σ sweep, 4 gens) | σ.25 ≈3.5x proxy gain vs σ.075 | trained-group deploy ≈4x; hidim +9% regret; all 5 groups ≈1x. σ.15 (1 seed): −3.0% [−.0174, −.0007] all-group |
| E2E-4 | all arms improve at K50 (phase 1) | no arm's K50 gain transfers to K100 |

**Findings.**
1. **Coverage is the dominant failure.** The hidim regression (−9 to −15%) is visible at K50 with CI excluding 0. Horizon only erodes the *late-aggregate* trained-group gain (+8% → +3%); the whole-curve-mean gain is flat in K (+4.7 → +5.0) [R27]. Not every untrained group suffers: fewact improves under R27 drift (+4 to +8%) and in E2E-3 arm A, but regresses in R24 (−26 to −75%) and E2E-1/2; never-trained act6h25 gains +10.1 to +12.5% (a and d CIs include 0) [R24].
2. **Coverage training is not sufficient:** R24 arm d trained on hidim and still lost 20% there. R26 left hidim out of training, so its hidim drift may partly be that omission [R24, R26].
3. **Screens.** K50 on trained groups (G3) vs held-out K150: ρ −0.01 [−0.30, +0.28] [R24]. **B8 K50 on all 5 groups (whole-curve mean)** is the cheapest measured valid proxy: ρ 0.79 [0.62, 0.89] vs a truth ceiling of 0.60, at 0.336 M transitions per candidate per seed set; retrospective, narrow population, needs a prospective test. Never use a 3-group mean at any K [R27].
4. **Truth is noisy:** whole-curve-mean split-half 0.60, late-25 window 0.19 [R27]. Avoid late-only fitness and late-window truth (R26 used it). The composite with `late_mode="min"` is fine (ρ 0.80) [R27].
5. **σ** raises trained-group but not all-group deployment gain; production σ 0.075 gives ≈0 real gain in 4 gens [R26].

### 3.6 Gates

| Gate | Result | Source |
|---|---|---|
| P1c `wave_gate.py` (K150, 5 groups × 6 families, fail-closed, OBF/strat/SPRT) | reproduces round11 REJECT, keyema ACCEPT, coresub REJECT at look ≤2 (134–227 s CPU); `cells` mode detects ≥10%; `strat` detects 5% with ≈160 units; T4 est. ≈1 min per gate with the default `--chunk 6` (not 48: a look has only 6 units per group, so 48 pads 8x, ≈6.7x slower; throughput_log §37 follow-up) | [P1c] |
| R3b fresh-seed CRN on 56 cells × 1 rep | ≈1–2 T4-min per wave (est.), CI ±6–8% | [R3b] |
| Deployment gate incl. hidim, B12 × 6 cells | accuracy 0.80 vs reject-all 0.86; hidim component ρ −0.24 | [R24] |
| R27 gate: paired CRN, B24 K50, 16 scen/group, all groups; reject if **any** group's UB < 0 | would have rejected every late drift (hidim UB −2.6 to −6.9%); ≈4 M transitions per decision (K150: ≈12 M) | [R27] |
| E2E-4 gate (K50, train groups) | phase 1: 10/11 accepts real, 0 significant regressions; plateau: 1/12 accepts. Missed one 2×K regression. Gated vs long ≈1.07x (≈0.7–1.35x); restarts alone ≈0 | [E2E-4] |
| Proxy-recipe gates | accepted every time while K150 regressed | [E2E-1..3] |
| S3-2 `load_parent` | refuses ungated/REJECT parents; exact flag-off | [S3-2] |

**Reading.**
- The base rate of real improvement is 12–14% [R3b, R24]. A gate's job is to **stop regressions from propagating**, not to find gains [E2E-4].
- It must test **per-group paired deltas over all groups, including hidim**. The R24 hidim component failed at B12 × 6, but R27 resolved hidim at B24 × 16 scenarios.
- E2E-4 adds a 2×K cell to catch horizon regressions.
- CRN pairing is worth ≈2.8x raw variance reduction, but only ≈1.3x over today's env-shared fval practice [R3].
- **How the gates fit together (provisional; neither is prospectively validated).** The cheap R27 rule and the P1c K150 gate catch different failures, so run them as two stages:
  - **Stage 1, cheap:** the R27 rule. Paired CRN on fresh seeds, B24 K50, 16 scen/group, **all** groups; reject if any group's delta has CI upper bound <0. Cost ≈4 M transitions. It catches coverage regressions: the hidim −9…−15% is visible at K50 [R27, R26].
  - **Stage 2, confirm, only on stage-1 accepts:** the P1c K150 gate. It catches horizon regressions that a K50 gate misses (E2E-4 rep1 wave 2: K50 accepted, but K100 regret rose +0.027 [+0.016, +0.039]) [P1c, E2E-4].
  - **Caveat on short waves:** E2E-4 shows that gating short waves buys ≈1.0x quality at equal compute. Use the gate as a safety check on adoption, not as a quality lever.

### 3.7 Refuted or ≈1.0x
- **Probes and cheap statistics:** dir_cos ρ 0.15, control-variate gain 1.00–1.02x [R18], Goodharted as an objective [R14]; echo E 1.11x [1.00, 3.39] [R21]; probe top-5 = random-5 [R15]; branch-and-tail [R2]. Log E/ag_regret as diagnostics only (<0.1% FLOPs) [R21].
- **Optimizers:** Ridge-TR +0.0020 ± 0.0011 (2 seeds, inconclusive) [P3], 1.02x [R4]; SNES/sepCMA worse [P3]; gsub 3.2x at K50, degrades at K150 [R4, R8]. Antithetic (+0.0002 ± 0.0015) is a search change, not instrumentation [P3].
- **Dense fidelity:** head DAgger K300 −10.9% [−0.252, −0.020], det-only; vs equal-compute CMA −0.067 [−0.167, +0.011] n.s.; do not quote 16x [R22]. Core refuted (held-out acc* ≤0.677 vs head 0.693; 0.49x rate); CMA harm on z1024 n.s. [R25]. The ceiling is the information available to a one-step rule [R25]. R28 locates it: multi-step, state-keyed, model/bootstrapped value information, not one-step signals [R28].
- **Allocation:** pop↑/scen↓ 0.76–0.86x [P2]; S12/λ12 0.47x [R1]. Keep 6 scen × pop 24.

### 3.8 Recommendations

**Baseline:** ≈12.6 wave-h per real improvement; mean Δ per wave −5% [R3b, prod-logs].

| # | Action | Expected effect | Confidence | Cost | Confirm on T4 |
|---|---|---|---|---|---|
| D1 | **Objective:** M1 combo + `include_catch=False`; catch on a ≥15-seed probe | proxy validity 0 → 0.34 [M1]; held-out unknown | high (proxy), low (held-out) | ≈0 | M1 T4 plan (§6) |
| D2 | **Coverage gate + lineage refusal** at mid-wave and wave end: per-group paired CRN over all groups incl. hidim, plus a 2×K cell; chain only on ACCEPT | safety. ≈1.0–1.07x at reduced scale [E2E-4]; inferred ≈1.1–2x on production waves [R3b, L digest] | medium | R27 rule ≈4 M trans; 7 groups × 8 families × ≥4 reps: ≈6–7 T4-min per gate (derived from R3b scaling; config uncalibrated, P1c calibrated 5 × 6) | timing; calibration on keyema and a near-null pair; prospective trial from a known-regressing start |
| D3 | **Keep K150 training; no K50 on G3.** Revert v1 F1/F2 and R1/R2's K50 allocations | avoids −11% [R24] | medium-high | 0 | R24 arm b at production shape |
| D4 | **All-group search fitness + `adversarial=True`** (whole-curve mean or fixed prod, never late-only). Do **not** use `group_agg` min or softmin τ0.5 (= U). softmin τ1 is half A's effect; A+softmin τ1 is untested | A−U hidim −10.4 pp, held-out −4.1 pp, all 3 seeds [R32] | medium | +50% vs G3 at K50 [R27] | prospective R27 test; R32 next arms: A+S1, A with larger `adv_eta`, more hidim scenarios per gen |
| D5 | `core_subspace_dim=0` | avoids the worst audited waves [R3b, R25] | medium-low | 0 | in the D2 trial |
| D6 | **Instrument:** S4-0 `diag` + `save_cma_state`; EvalDB `db_path`; E/ag_regret logs | 1x; gives full-scale noise and σ-vs-null | high | host-only | GPU bitwise of diag mode |
| D7 | **σ0 = 0.15** (`sigma0` kwarg, §30) **with `adversarial=True`** | R29: held-out 1.37x vs σ .075 (own loop, 10 gens). R32 (production loop, 15 gens): under uniform weights the held-out gain does not reproduce (−0.7%), but with A it does (−4.8% [−7.4, −2.6]) | medium-low (3 seeds; absolute levels differ between R29 and R32) | 0 | §6: ≥5 seeds, ≥30 gens; σ.075 vs .15, both with A |
| D8 | Wave length: no change as a lever | gated short ≈ long [E2E-4]; R11's short-wave advantage is observational (n=7, confounded) | — | — | E2E-4 production confirmation |
| D9 | Run production waves on the faster stack (§2) **only after** D1–D2 are active | throughput multiplies wave-hours; before D2 it multiplies artefacts [R3b, R11] | high | §2 | §6 |

**Open question that sets the ceiling.** Can any objective see hidim/fewact transfer? **Partly answered [R29]:** the 5-group z-normalised proxy *does* see the hidim loss (population mean −0.03 to −0.12 on identical envs for large σ, every seed). The uniform mean then lets 4 improving groups outvote it. So the remaining gap is aggregation, not visibility. With that recipe every σ arm made real held-out gains in 10 gens (−4.8 to −6.6% on a never-searched shape), against ≈0 for the old recipe [R26]. **R32 revises the mechanism.** Under uniform weights the selected elites are *above* average on hidim (elite z +0.35). The problem is proxy reliability: hidim's per-term ρ_t is ≈ −0.2 to 0.2, the lowest of any group. So per-candidate min or soft-min selects on noise. Adversarial weighting helps because it raises hidim's weight persistently from centre validation, letting the small true signal accumulate. The levers that follow are more hidim replicates per generation and the R27 gate, not sharper aggregation.

**What limits the rule itself: the R28 answer (base16 only).** The binding limit is the rule's lack of multi-step, model-based value information.
- Used as a corrective policy term during K150 (α·standardize(CE-Q*)), own-experience CE-Q* cuts held-out regret by **−34% [−0.490, −0.255] at α=1, −43% at α=3**, with 23/24 scenarios better. Stoch and noisy gain too. A magnitude control gives nothing.
- For scale, the best head DAgger was −0.124 [R22, R25].
- **New highest-ceiling discovery lever (D10):** a memory that stores (key, a) → (r̂, next-key) transition links and runs a few steps of value iteration or TD over slots.
- Caveats: CE used the true state id and t; it is not yet a learned rule; hidim/pixel would need learned state aggregation. Do not add n-step returns or visit counts as rule inputs (≈0 gain).
- Future fidelity targets should be Q*/CE-Q*-like, not the β=3 Q^π teacher [R28].

**R30 update: CE-Q* works without the true state id. It is landed behind a flag.**
- Online leader clustering of the rule's own EMA-centred key (cos ≥ 0.9, 64 slots per lane) matches true-id CE on base16, fewact and hidim.
- The deployable stationary form (`ND_CE_PLAN=1`, 20 discounted VI sweeps, no horizon knowledge) cuts held-out regret ×0.2–0.6 at α=3.
- The coordinator re-ran it on the branch: base16 ×0.52, hidim ×0.59. Flag off is bitwise (CMA sha f7e45a77).
- Design rule: splitting states is harmless; merging them is fatal. So over-provision slots and use a high θ; never a fixed k.
- **D10 next steps:**
  1. ~~Expose `ce_alpha` to CMA and run a discovery wave with the flag on~~. **Done [R33]:**
     - Discovery with CE works; most of the gain is the planner itself.
     - Raw `ce_alpha` training is noise: fix α instead (ONfix arm, untested), possibly at R30's α=3, or train log α with its own step size.
     - CE does not fix the hidim regression (+13–19% vs the matched baseline).
     - **Fixed-α follow-up done [R34]** (5 seeds × 30 gens, α fixed at 3, ce_alpha not trained): co-adaptation is real but small. FIX3 (searched with CE) − OFF+CE (CE bolted on) = −1.7 pp start-off regret all-7 whole-curve [−3.1, −0.3], late-25 −5.8 [−10.2, −2.4], every seed negative. Only FIX3 beats the undiscovered start+CE significantly on all-7 (−3.6% vs −1.5%); late in the curve OFF+CE is no better than start+CE (+5.6%). Cost ×1.365 s/gen (CPU). hidim/hidimlong still regress in both arms (FIX3 a little less). **Owner decision:** production discovery with `ND_CE_PLAN=1 ND_CE_ALPHA=3` (ce_alpha untrained), optionally `ND_CE_WARM=1 ND_CE_SWEEPS=2` to cut the per-gen cost (log §35; quality effect untested). Open: the equal-wall-time comparison (OFF run 1.37× the gens).
  2. Test pixel/catch/noisy observations, plus stochastic biglong at α=1.
  3. Measure T4 latency at B24–256.
  4. Score on the deployment recipe.

---

## 4. Deploy benchmark and the continuous system

### 4a. Benchmark redesign (`final_bench` / `run_bench`)
**Bottom line.** The 17-env × 2-fixed-seed suite cannot rank the current rule pool. Protocol A gives ×2.0 equal-power T4 time, modelled from CPU variance plus logged T4 walls; it was not re-measured at full scale [R23]. Compile-once stacks on top [P6]. 64k truncation is not validated [R23].

| Finding | Number | Source |
|---|---|---|
| Protocol A (drop dead envs + Neyman seeds + paired fresh seeds) | model ×2.04 [1.95, 2.11]; empirical ×1.97; conservative ×1.65 | [R23] |
| Envs with detectable rule signal | 1 of 10 live (MNISTBandit R(2) 0.96); others ≤0.19 | [R23] |
| Current ranking quality | Kendall τ 0.201; P(top-1) 0.14 vs chance 0.125 | [R23] |
| 2-fixed-seed winner's curse | in-sample 3.95 → held-out 0.67 (83% shrinkage) | [R23] |
| Deploy best-of-N (N full runs, pick by training reward) | ×1.65–2.3 on bimodal envs; harmful at a fixed budget on stoch MDPs | [R7] |

**B1 patch** (sha a672ff23): opt-in protocol A (`final_bench.py --protocol A --round R`, CRN seed block `1000*round+k`); fixes: loud ERROR rows for Seaquest/FrozenLake, `eval_seed` replaces `PRNGKey(999)`, synced timer, `CONTRAST_DIR` leak (seq==fresh, coordinator-verified). Default path byte-identical (sha 052c387c); gen_final_table identical on 8 tags [B1, ledger 23:19]. Not fixed: bugs 2, 4, 7 and the hardcoded `sys.path`. `ND_SUITE_FAST` is **not exact** (MemoryChain, Breakout diverge); use only with a distributional check, which P6 did not run [P6].

**Next steps.** B-1: T4 confirmation of R23, 8 rules × 12 envs × fresh seeds 100–109 (≈960 runs, ≈25 min with P6); pass if model multiplier ≥1.8 and protocol-A τ ≥ current n=4 τ [R23]. B-2: B1+P6 bitwise on T4. B-3: add 2–3 deliberately different rules and re-derive Neyman shares [R23]. B-4: sign-flip permutation test instead of small-n bootstrap; round ledger [B1, R23]. B-5: validate shipped artifacts at ≥16–64 fresh seeds per arm (63/arm at p=0.5) [R19]. B-6: best-of-N lane cost on T4 at N=2–4 [R7].

### 4b. Continuous system (`rule_cont.py` / `cont_train.py` / `contenvs.py`)
**Bottom line.** Continuous throughput work is on hold until the mechanism produces net-improving rules.
- For all 14 saved rules, late regret > after-1-update regret, and none beats the LR×0.05 control [R20].
- `cont_bptt` meta-grad is exactly 0 on 44/45 leaves [R20].
- C1cont fixes the meta-gradient, but it needs **both** `target_grad` and `exact_adam` (AD vs FD ≤1%).
  - Cost: 2.2–2.4x time and 6.3x activation memory.
  - Its fixed-path run is net-improving vs no-update only on cbanditd: −0.0527 [−0.0563, −0.0492] [C1cont].
  - Against pre-training regret, the LR×0.05 controls are net-improving on all 3 tasks (−0.032 / −0.0036 / −0.0022) [C1cont addendum].
- `rel` fitness tracks Δ with |ρ| ≥0.94. Legacy fitness flips sign at the high-LR centre [C1cont].

**Carried patches** (verified, not prioritised):

| ID | Class | Measured | Status |
|---|---|---|---|
| LL4 (A..V) | A/F/V exact; rest rounding | CPU B32 +8%, B128 +14%; on C1's path XLA temp −14% | in INT |
| LL7 C1+C4 | rounding | proxy FLOPs −7.4%, bytes −8.4%; CPU neutral | needs rebase onto LL4-V and a new VJP test |
| P5 `while` / `chunked:16` | exact / rounding | §1.2; compile 91.9→38.7 s | in INT, opt-in; not reverse-differentiable. Pins: jax 0.12.1, brax 0.14.2, mujoco 3.3.7 |
| Spring backend | semantic | dynamics decorrelate in 10 steps | rejected [R5] |

`contenvs.py` changes are limited to `backend=`/`linesearch=`. The default path is bitwise, and the backflip reward logic is untouched [INT/BUILD, P5].

**Gate for resuming continuous throughput work:** a rule with Δ vs no-update CI excluding 0 on ≥2 of 3 tasks that also beats the LR×0.05 control on fresh CRN seeds.

**Experiments, in order** [C1cont, R20]: C-1 ≥2000-iteration fixed-path BPTT, lr_scale ∈ {−3, −2, −1}; C-2 `rel`-fitness CMA (`NANODISCO_CONT_FITNESS=rel`, `NANODISCO_CONT_FIXED_LR_SCALE=-2`) vs legacy; C-3 T4 FD re-check (§6); C-4 no-update control in every fitness, full-curve AUC, per-leaf grad-norm assert; C-5 Brax only after C-1/C-2, ≥5 seeds, PPO reference (`bench/ppo_clean.py` read-only); C-6 T4 tps of LL7/P5.

---

## 5. Implementation plan after 02:00 UTC

**Rules for every step.**
- Make one verified commit per step, on a branch from HEAD (code = 9d056a9). Stop at the first failure.
- Use plain `git apply` / `git am`. `--recount` breaks the LL2 diffs [ledger 22:12]. Run a hunk-count check after any relay transcription [ledger 22:35].
- No step touches `bench/ppo_clean.py` or the backflip reward logic.
- Library defaults stay bitwise or rounding-gated. Semantic flags (M1 objective, `include_catch=False`, `core_subspace_dim=0`) are opt-in. Turning them on in production launchers is an owner decision.
- **Commit order ≠ run order.** INT goes first because the discovery patches must be rebased onto it anyway. Production waves do not run on the faster stack until steps 7–11 are active (D9).

**Shorthand used in the verification column:**
- **CB** = `python bench/check_cma_bitwise.py`.
- **FP** = `python bench/fingerprint.py` (after step 2).
- **PG** = `python bench/perf_gate.py --quality-only`.

| Step | Commit | Class | Verification (all must pass) |
|---|---|---|---|
| 1 | `git am reports/prototypes/INT/series/*.patch` (19 commits) | per title | (a) `git rev-parse HEAD:nanodisco` = 8b0f7a5b…, `HEAD:bench` = e275179e… [chk]. (b) PG after 0007, 0011, 0019; `PG --only continuous` after 0018, 0019 [INT/BUILD]. (c) `ND_SIM_COLSCATTER=0 ND_NOV_FROM_SIM=0` CB: sha f7e45a77, hist bitwise to base; defaults: same sha, hist Δ ≤1e-7 [chk]. (d) FP vs base reproduces the INT/BUILD list: pg/cma/phys bitwise; disc_v1 ≤3.7e-3; disc_v10/v9 and groups ≤6e-8; cont params ≤1.1e-5 |
| 2 | Tooling: `bench/fingerprint.py` (from `scratchpad/arch/forge/INT/`), `bench/check_cma_bitwise.py` (from `prototypes/LL5/`) | none | FP at HEAD twice, in separate processes: 8/8 parts bitwise |
| 3 | LL3 PATCH2 + the one-line `_cc.enable_if_unset()` in `cma_refine_groups` | exact | CB cold (empty `ND_COMPILE_CACHE_DIR`) and warm, same as 1(c); `FP --parts groups,cma` bitwise; restart ≈47 s vs 158 s at the LL3 config; `ND_COMPILE_CACHE=0` disables the cache |
| 4 | LL3 PATCH3 | exact | `FP --parts groups,cma` bitwise; CB unchanged |
| 5 | LL3 C2 env cache per rotation (re-port onto P1a) | exact | ≥4-gen groups run crossing a rotation boundary: fits/hist/best/rule bitwise vs step 4 |
| 6 | LL3 PATCH4 prewarm (re-port; `ND_PREWARM_THREADS=1` kill switch) | exact | bitwise as step 5; cold init+gen0 below step 5; record peak RSS |
| 7 | P1c (`chmod 755 bench/gate_adopt.sh`) | tooling | applies clean [chk]; FP unchanged; `python bench/wave_gate.py` reproduces keyema ACCEPT and round11 REJECT at look ≤2 [P1c] |
| 8 | S3-2 rebased onto INT | exact flag-off | CB unchanged with flags off; `ND_SNAPSHOT_META=1` changes only the file's 'meta'; `python reports/prototypes/S3-2/roundtrip_test.py TREE SNAP.pkl LEGACY.pkl WORKDIR` passes. (VERIFY.md's `harness.py`/`compare.py` are not archived; re-create or rely on CB) |
| 9 | S4-0 rebased onto INT | exact flag-off, host-only | `reports/prototypes/S4-0/s4_0_run.py` + `s4_0_compare.py` per VERIFY.md: resume bitwise across processes; CB unchanged with diag off |
| 10 | M1 rebased onto INT (P1a fix A + LL2 C12); remove the K50 `sh_schedule` example; make `include_catch` overridable outside the JSON (default True) | defaults exact; flags semantic | CB defaults sha f7e45a77 (INT defaults: hist Δ ≤1e-7). M1 `tiny_wave.py` (script text in summaries/M1_summary.md) with `exact_engine=False ND_SIM_COLSCATTER=0 ND_NOV_FROM_SIM=0`: defaults 55481a9b, combo 0b16d06b, combo no-catch a3f79fcd as on HEAD [M1]. If not bitwise, document it as rounding with hist Δ ≤1e-6. PG passes |
| 11 | EvalDB `db_path` only (from P3, rebased) | host-only logging | CB bitwise with `db_path` set vs unset |
| 12 | B1 | default exact | `final_bench` default subset JSON sha 052c387c (Catch, DeepSea, v10, nseeds 1); gen_final_table byte-identical on 8 tags; bug-6 seq==fresh [B1] |
| 13 | P6 merged by hand with B1 (`pixelenvs.py`) | exact default | 42/42 (env, seed) curves bitwise vs `ND_LEGACY_BENCH=1` **on this tree**; 0/42 final/peak mismatches; do not compare against pre-B1 `tput` |
| 14 | T4P | tooling | `--dry-run` lists 17 checks; `all --quick` on CPU FAIL=0. Config: `T4C_UNROLL_VALUES=1,4` (split into `ND_ROLLOUT_UNROLL`/`ND_GRU_BWD_UNROLL`), `T4C_DISCO_NEW_KW='{"exact_engine":true}'`, **`T4C_PROJ_DIM=34`** |
| 14b | N1 via `reports/prototypes/N1/N1_on_INT.diff` | defaults exact; flags statistical | CB defaults sha f7e45a77 and hist == step 1; `ND_RETR_DTYPE=fp16 ND_SLOT_DTYPE=fp16` CB gives a finite, different sha (0f8edb18 on INT) |
| 15 | Optional: PROJ_READ raises on a mismatched `proj_dim` | default path bitwise | FP bitwise; a unit call with proj_dim=16 raises |
| T | **T4 session** (no commit): §6 | — | GPU vs GPU only; CPU shas are not the reference on GPU [LL5, L6] |
| 16+ | Gated by T4: `batch_val_evals` default; P4 vs COLSCATTER/merged read; fp16 tier (after N1 final); P7 files (keep gymnax 1.x; no pin); LL6 A (rebase; A/B only); S2-C (only if catch stays ranked); LL7 (after the §4b gate) | rounding / statistical | rounding: PG + FP tolerance + CB hist Δ ≤1e-6. Statistical: N1 TOST + inner-learning validation curves not degraded on K150 deployment groups |


**Status of these steps on `claude/clever-ride-mwxu0k` (03:05 UTC, 15 Dec).** Every landed step passed its listed verification. Details are in `throughput_log.md`, by section number.

| Step | Status |
|---|---|
| 1 | done: 193d9b3…504c3da (§12) |
| 2 | done: 388dc1e |
| 3 | done: 5f44df7 (§13; warm 4.3x) |
| 4 | done: e9c8a6a (§14) |
| 5 | done: 1517f2d (§15) |
| 6 | **deferred**: needs a re-port to the P1a jit-arg signatures; worth only ≈10% cold start |
| 7 | done without the launcher edit (owner decision): b7dfae6 (§16) |
| 8 | done: b1e3b2a (§22) |
| 9 | done: ce162c4 (§23) |
| 10 | done: M1 commit (§27). The old pre-INT M1 shas are environment-specific; HEAD vs patched is bitwise on this machine |
| 11 | **superseded**: for `cma_refine_groups`, S4-0 `diag` (ce162c4) already writes per-gen x, fits, term_fits, reps, w, σ and seeds to `out_path.diag.npz`, a superset of P3 EvalDB. Port EvalDB only if single-group `cma_refine` needs it |
| 12 | done: de30f54 (§17) |
| 13 | done: 3ad67dc (§18) |
| 14 | done: 9aee465 + e369f82 (§19). The disco check now compares the default engine with `exact_engine=False`; CPU smoke FAIL=0 |
| 14b | done: 40934e5 (§21) |
| 15 | done: see the commit "PROJ_READ: raise on mismatched proj_dim" (§26) |

**Added after this plan was written:** R30 CE planning.
- e2b98fd: the flag itself.
- 9f31c81: deploy/suite wiring.
- 548b795: discovery wiring, plus the `ce_alpha` train key.
- See §20, §24 and §25.
- R31 (deployment A/B, §32) is done: `ND_CE_ALPHA` defaults to 3.
- R33 (discovery with CE, §33) is done. `apply_artifact_arch` now turns CE on for CE-trained artifacts; `ND_CE_AUTO=0` opts out.
- R35 (CE grouping quality vs capacity, v2, 11 envs × 16 seeds) is done: at 64 slots better grouping gains nothing (Oracle-64 vs CE-64 +0.02 z [−0.24, +0.25]; exact-64 +0.03, recenter-64 −0.03); the headroom is capacity (Oracle-256 +0.29 [−0.07, +0.68], ×1.75–2.1 wall; key-grouped CE-256 −0.12, losing SpaceInvaders/Seaquest). VI over the dense (C,A,C) model dominates CE-256's cost. Keep CE-64. Next: exact descriptor at 128–256 slots with warm-started V (`ND_CE_WARM=1`, 2–5 sweeps, log §35) to buy capacity at CE-64 cost. Summary `reports/prototypes/summaries/R35_summary.md`.
- R36 (exact descriptor at 128/256 slots with warm-started VI, v2, 11 envs × 16 seeds) is done.
  - **ex256w2** (`ND_CE_DESC=exact ND_CE_SLOTS=256 ND_CE_WARM=1 ND_CE_SWEEPS=2 ND_CE_FAST=1`): +0.15 z vs CE-64 [−0.25, +0.50] at ×1.144 pure compute; +0.96 vs off with 11/11 envs up. Warm VI removes about 85% of the 256-slot cost (Oracle-256 ×1.97).
  - It meets the bar (≥ +0.15 z at ≤ ×1.15) only on point estimates, and the SpaceInvaders/Seaquest regression remains (−1.06/−0.80, CI < 0).
  - Capacity helps bsuite/misc (+0.47, CI > 0) and hurts MinAtar (−0.22), Breakout aside.
  - ex128w2 is free (×1.00) at +0.07 z.
  - **Owner decision:** keep CE-64 for now; adopting ex256w2 needs a confirmation run (v11exp or seeds 16–31).
  - Next idea: capacity without the pixel loss, e.g. open new slots only while the blocked rate is low, or keep nearest-centroid assignment once a lane is full.
  - Summary `reports/prototypes/summaries/R36_summary.md`, scripts `reports/prototypes/R36/`.
- R34 (fixed α3 CE during discovery vs CE bolted on afterwards) is done: −1.7 pp all-7 [−3.1, −0.3], ×1.365 s/gen; summary `reports/prototypes/summaries/R34_summary.md`, scripts `reports/prototypes/R34/`.
- **Landed (§28):** an opt-in non-compensatory group aggregator in M1's `norm_combine` (R29: soft-min `−τ·logsumexp(−z_g/τ)` or worst-group over per-group population z-scores). Defaults stay exact.
  - **R32 result:** min and softmin τ0.5 are ≈ uniform; softmin τ1 gives half of A's effect. Keep `group_agg=None` with `adversarial=True`. The flag stays opt-in for the A+softmin τ1 test.
  - Note: the existing `adversarial=True` weights are *centre*-level and capped at 2/n_terms. They are still a per-candidate weighted mean, so they do not stop a candidate from trading hidim for the other groups.
  - Test design: the R29 harness at σ.15 with uniform vs adversarial vs soft-min, scored on hidim Δ and a held-out shape.
---

## 6. T4 confirmation checklist

**Throughput (transitions/s)**
- [ ] `perf_ab.py --platform cuda --base 9d056a9 --rounds 3 --batches 64,512,2048`: INT vs base tps. Expect 1.08–1.5x [INT/PERF, critics].
- [ ] `t4_confirm.py all` (17 checks, ≈89 T4-min), configured as in step 14 [T4P].
- [ ] `perf_profile.py` at discovery shape: retrieval share. If <40%, no fused kernel [critics].
- [ ] Groups CMA s/gen at **production shape** (pop 24, scen 6, B24, K150), INT vs base. The −15% was measured only at the tiny config [INT/PERF].
- [ ] `batch_val_evals=True`: hist Δ ≤1e-6 and s/gen (LL5 predicts −59% kernels/gen) [LL5].
- [ ] GPU run-to-run determinism: FP twice on the T4 [L6].
- [ ] Compile cache: `jax_explain_cache_misses=1`. Change one scalar leaf between phases: 0 misses with `exact_engine=True` [P1a].
- [ ] XLA flags inside T4P [L4].
- [ ] fp16 TC tier. Implement the real fused retrieval kernel: hand-written CUDA (Pallas/Triton are refused on sm_75), fp16 MMA, fp32 accumulation, fp32 softmax statistics, SIM_SCATTER/COLSCATTER semantics, behind `ND_RETR_DTYPE`. Unit-check it against the N1 emulation on recorded (q,K,V,mass): max read error ≲1e-3. Re-run `~/exp/N1/harness.py`-equivalent cells on the T4 vs GPU fp32 plus the head1e4 reference: TOST ±25% SD, add B24 and K400 cells. Rank test with ≥48 heads. Then retrieval-kernel time and tps at M=1024 [N1, L4].

**Discovery quality**
- [ ] One production wave with S4-0 `diag` + EvalDB: full-scale noise/signal and σ-vs-null [S4-0, P3].
- [ ] M1 T4 retest: `collect.py` B24 K151, all 7 groups, 32-input catch reference, ≈3 GPU-h. Accept if b−a' validity > 0.15. **Report proxy-vs-deployment rank agreement** [M1].
- [ ] Gate timing (default `--chunk 6`; `--chunk 48` would pad each 6-unit look 8x, ≈6.7x slower) and calibration (`--no-stop` on keyema and a near-null pair). Compare the R27 any-group-UB<0 K50 rule with P1c K150 on the same pairs [P1c, R27].
- [ ] Prospective R27 test: B8 K50 G5 vs K150 truth on a fresh population [R27].
- [ ] E2E-4 at production scale from a **known-regressing start** (A long / B gated / C ungated, ≥3 seeds, ≈14 T4-h) [E2E-4].
- [ ] A/B waves: legacy vs combo vs combo-no-catch, scored on the deployment recipe + a ≥15-seed catch probe [M1].
- [ ] σ (R29 follow-up):
  - Design: the R29 3-arm design plus (i) σ.15 + soft-min group aggregator and (ii) decay 0.25→0.1. Use ≥5 seeds, ≥30 gens, B24, scen 6, all 7 groups.
  - Truth: K150/B24 with ≥24 scen/group, plus ≥2 held-out shapes (s24a6, and hidim with 6 actions).
  - Accept a σ change only if hidim's Δ CI is not above 0 **and** held-out beats σ.075 [R29].
- [ ] R28 follow-ups (CPU first, then T4):
  - (a) ~~CE-Q* with learned state aggregation~~: done on CPU (R30, `ND_CE_PLAN`). On the T4: B24–256 latency of the CE block, pixel/catch/noisy obs, a discovery wave with `ce_alpha` in the CMA vector, and deployment-recipe scoring;
  - (b) a prototype rule with transition-linked slots plus k-step VI, scored on deployment regret;
  - (c) refit the head to CE-Q*/Q* targets instead of the teacher [R28].

**Benchmark**
- [ ] B-1 R23 confirmation (≈960 runs) [R23].
- [ ] B1+P6 bitwise on T4; `ND_SUITE_FAST` distribution check [P6].
- [ ] Best-of-N lane cost on T4 [R7].

**Continuous (only after the §4b gate)**
- [ ] C-3 FD re-check (fp32, matmul precision highest) and exact-path memory [C1cont].
- [ ] C-6 LL7 flags 0/1 (check the 65-wide ZCOL tile; pad to 72) and `cont_physics_ab` at B512–8192 [LL7, P5].

---

## 7. Appendix: source conflicts and placeholders

**Resolved conflicts** (the later or more direct evidence wins).
1. **K50 validity.**
   - R1/R2 measured agreement with K150 *fitness* at a fixed centre. R24 measured held-out *outcome after optimisation* on G3 (ρ −0.01). R27 finds K50 on G5 at the truth ceiling.
   - Resolution: K50 on trained groups only is invalid [R24, R27]. K50 on all groups is the best measured cheap proxy, pending a prospective test [R27].
2. **Catch.** v1 and R1 recommended replicates (reliability ×6.8). M1 shows averaging lowers MDP validity and dropping catch is ≥ keeping it. M1 wins for ranking.
3. **P2's 1.25x** was measured with the legacy objective. On the fixed objective, allocation is 1.02x [M1].
4. **Short waves.** R11 (observational, n=7) favoured short waves. E2E-4 (controlled, reduced scale): gated short ≈ long, restarts ≈0. Neither is at production scale.
5. **Flash/megakernel.** Claims went from 3–10x down to audited ≤1.4x / "not measured facts" [L4, L5].
6. **README application order** vs [chk]. M1, S3-2, S4-0, P3 and LL6 A do not apply on INT. B1 and P6 conflict in `pixelenvs.py`. §5 orders the rebases.
7. **N1** is interim, partial and "PASS so far". A 1e-4 head-perturbation reference is being added [ledger 23:47].

Also resolved in the body: LL3 C7 vs LL5 C3 (§2.3); P1a reclassified rounding (§2.1); R22's 16x (§3.7).

**Placeholders still open.**
- ⟨N1 final⟩: §1.2, §2.4, §6.
- ⟨R28 information ceiling⟩: §1.3, §3.7, §3.8, §6.
- ⟨Gate reconciliation P1c vs R27⟩: §3.6.
- Coordinator to confirm the provisional use of the M1, R26, R27 and E2E-4 finals.
