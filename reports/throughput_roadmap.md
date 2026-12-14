# NanoDisco throughput roadmap: every lever, ranked, to be executed

**Status: DRAFT v1.** Built from round-1 measurements and verifier verdicts (this session), the repo's own
T4 reports, and first-principles arithmetic. The round-2 deep investigation (6 lenses + adversarial verifiers,
workflow `wf_c7cfbee3-87b`) is still running. When it lands, each row gets its measured/verified range and a
verdict, and this note changes to v2.

How to read the rows:
- **Multiplier** applies to the stated metric only, never to the whole program unless said.
  Ranges marked *est.* are arithmetic or reasoning, not measurements.
- **Exactness**: `exact` (same values), `rounding` (float reassociation only), `statistical` (training-time
  randomness changes; needs a multi-seed curve-equivalence check), `semantic` (changes what is computed or
  optimized; needs a quality validation).
- **Effort**: S < 1 day, M a few days, L ~1-2 weeks, XL multi-week or custom kernels.
- **Status**: `DONE` (on this branch, measured on CPU), `VERIFIED` (prototype checked by an adversarial verifier,
  not merged), `PROPOSED` (reasoned, not yet prototyped).

## 0. The binding constraint

Inner-loop transitions/s is a proxy. The research program is limited by **discovery fitness evaluations per
GPU-hour at long inner horizons**:
- The reports say pixel-era discovery is blocked because fitness needs 64k+ interactions per evaluation.
- Instability (inversion) appears at 32-96k interactions, beyond the current fitness window.

Cost per CMA generation ~ pop x scen x B x K x horizon x (rollout + rule + replay/backward + validation).

On a T4, the original code reached ~454k transitions/s at the plateau. That is about 7% of fp32 peak and
about 15% of HBM bandwidth. Most of the hardware is idle, because the loops are sequential (rollout and GRU
backward) and fragmented into thousands of tiny kernels.

Secondary metrics:
- Benchmark-suite wall time: 17 envs x 3 seeds, serial, compile- and validation-heavy.
- Continuous end-to-end throughput: Brax physics-bound, ~12k tps vs 95k physics-only.

---

## A. Discovery loop: exact or rounding levers on evaluations per GPU-hour

| ID | Lever | Multiplier (metric) | Exactness | Effort | Status / evidence |
|---|---|---|---|---|---|
| A1 | Launch-minimal agent replay (rollout computes only sampling ops; custom GRU VJP; batched heads/keys/weight-grads) applied to every discovery fitness program | T4 kernels/step 2.5x fewer (discrete); est. 1.3-2x at small per-member batch, 1.0-1.2x at full discovery width | rounding | done | DONE (`meta_train._rollout_then_grad`). `blackbox_cma` calls `scan_online_inner_updates_adam_curve`, which already takes the fast path. |
| A2 | Shared-QK dual read, conf=1/Z, block pi_in | -19% FLOPs/transition discrete; est. 1.1-1.2x at plateau | rounding | done | DONE |
| A3 | Cheaper fitness validation: `modal_returns` is a Python-unrolled 20-step greedy rollout over B*S=512 rows (16x the rollout's rows) every 5 inner steps; `zero_hidden_regret` runs a full agent forward over 2560 rows. Share the t=0 rows between them, scan instead of unroll, compute only the logits path (no keys/heads), and hoist `log(transition_probs)` out of the loop | Validation est. ~20-25% of discovery FLOPs -> est. 1.1-1.3x on generations/hour | exact/rounding | S | PROPOSED (arithmetic: one validation ~ one inner step of retrieval FLOPs) |
| A4 | Raise validation stride in fitness (5 -> 10) for the early part of the curve; keep stride 5 only in the late window that the strict fitness weights most | est. 1.05-1.15x | semantic (fitness definition) | S | PROPOSED |
| A5 | Fuse validation with the next inner step's rollout (same params, one loop) | 1.1-1.2x at stride 1; negative at stride >= 8 | rounding | M | VERIFIED-plausible (round 1); only worth it at small strides |
| A6 | One program for all shape groups (pad groups to common shapes, or run groups concurrently as separate streams) instead of sequential per-group jit calls with host sync in between | est. 1.1-1.5x when per-group work is below the GPU plateau | exact | M | PROPOSED |
| A7 | Overlap host work with device: build next generation's env batch (`make_envbatch` Python one-hot triple loop; `q_tables` computed twice per env), CMA eigh/update and logging while the device runs | est. 1.05-1.3x (host share unmeasured) | exact | S | PROPOSED |
| A8 | Compile once per discovery wave: persistent compile cache / AOT for popfitness programs (per group x per pixel env) | saves minutes per wave; matters for short waves | exact | S | PROPOSED (compilecache exists, not used everywhere) |
| A9 | Fresh-memory slot windows: while memory fills, run retrieval over the filled window only; closed-form for the empty tail | 1.5x at K=4, ~1.1x at K=30, ~1.04x at K=150; ~5x longer compile | rounding | M | VERIFIED (round 1), not merged |
| A10 | Population-level common random numbers: step-0 rollout and env reset are identical across pop members (same agent init, env, RNG); compute once and broadcast | est. 1/K saving: 1.02x at K=50 | exact | S | PROPOSED, low value |
| A11 | More lanes per GPU: fp16 slot storage (validated quality-neutral) halves memory state, so 2x pop x scen fits in 16 GB; run 2 CMA restarts/waves concurrently on one T4 when one run is below the plateau | est. 1.2-2x GPU utilization if not at plateau | exact (storage validated) | S | PROPOSED; check per-wave lane counts vs plateau |

## B. Inner loop on the T4: kernels and precision

| ID | Lever | Multiplier (metric) | Exactness | Effort | Status / evidence |
|---|---|---|---|---|---|
| B1 | **Persistent rollout megakernel** (Pallas/Triton): GRU cell + policy logits + gumbel-argmax + procedural MDP env step for all 20 timesteps in one kernel, per-lane state in SRAM/registers. Same for the GRU backward scan (1 fusion + 1 GEMM per step today). | est. 3-8x on the sequential-loop share; est. 2-4x inner-loop tps at B32-B64 (launch-bound regime), 1.2-2x at discovery width | rounding | XL | PROPOSED (round-2 gpu-roofline lens is quantifying) |
| B2 | **Fused flash dual-read retrieval kernel**: QK, softmax, AV for both reads plus the written-row patch, without materializing (B,Q,M) in HBM | 1.1-1.3x at M512, 1.3-1.7x at M2048 (T4, unmeasured) | rounding | L | VERIFIED-plausible (round 1 Pallas prototype passed equivalence in interpret mode) |
| B3 | fp16 tensor-core GEMMs (fp32 accumulate) for retrieval and agent GEMMs | fp16 retrieval was quality-neutral but only 7% on the old code (sequential loops dominated). After B1 removes that bottleneck, est. 1.3-2x at plateau | statistical (validated neutral for retrieval) | M | PROPOSED; re-validate quality with 4+ seeds |
| B4 | XLA GPU command buffers / CUDA graphs over while/conditional bodies (`--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL`) | 1.0-1.5x at B32-B64; ~1.0 at B512+ | exact | S | VERIFIED-plausible; test now with `bench/perf_ab.py --xla-flags` |
| B5 | Batch geometry: never run a single B32 program on the GPU. Vmap seeds/envs/pop so every launch has >= 512 lanes. | Original T4 curve: B64 240k -> B512 436k = 1.8x per lane-second | statistical (batching changes summation order only) | S-M | Partially DONE (`eval_discovered_many`) |
| B6 | fp16 slot storage by default (quality-neutral per reports): halves bytes for the slot tables | est. 1.05-1.15x at plateau plus 2x capacity | statistical (validated) | S | PROPOSED |

## C. Inner loop: exact algebra and dataflow

| ID | Lever | Multiplier (metric) | Exactness | Effort | Status / evidence |
|---|---|---|---|---|---|
| C1 | Hoist rule-parameter-only work out of the K-step scan (weight x scale products, block-weight assembly, padding); rule params are constant for the whole inner run. Check in the HLO whether XLA already hoists them. | est. 1.02-1.1x | exact | S | PROPOSED (round-2 rule-algebra lens checking the HLO) |
| C2 | Cache per-slot projections at write time (slot values through linear consumers): only `retrieved_new` qualifies, because `retrieved_old` feeds a max over actions | ~0 (projecting V costs about what it saves when M >> Q) | rounding | M | DEAD END (measured arithmetic this session) |
| C3 | Static zero-cost heads cut from backward (discrete + continuous) | 1-3% | exact | done | DONE |
| C4 | Sort-free top-2, write-key gather, temp folded into query | ~1-4% | rounding | done | DONE |
| C5 | CPU-only: (B,Q,M) layout for contiguous softmax reductions | 0-20% CPU only, neutral on GPU | rounding | S | A/B inconclusive in noise |

## D. Evaluation and benchmark suites (wall time)

| ID | Lever | Multiplier (metric) | Exactness | Effort | Status / evidence |
|---|---|---|---|---|---|
| D1 | Module-level jitted `eval_discovered`/`eval_pg` (compile once per shape) | **13-16x per repeat call** (CPU, measured) | rounding | done | DONE |
| D2 | Vmapped multi-seed eval (`eval_discovered_many`) | 1.15x CPU; est. 1.5-3x T4 at B32 | statistical (summation order) | done | DONE (final_validation uses it) |
| D3 | Same treatment for the pixel/gymnax benchmark (`run_bench`, `final_bench`): it uses eager `lax.scan` with closures, so it re-traces per run. Make it a module-level jit; vmap the 3 seeds; compile once per env | est. 3-10x on suite wall time (compile is a large share of 4-26 s runs) | rounding/statistical | S-M | PROPOSED (round-2 pixel lens measuring) |
| D4 | Cheaper greedy validation in the pixel bench: a 400-step sequential chunk every 25 inner steps is a large share of sequential depth. Vmap over chunks or env copies, shorten chunks with equal statistics, or evaluate saved checkpoints in one batched pass after training | est. 1.3-2x on pixel run wall time | exact if batched over the same checkpoints | M | PROPOSED |
| D5 | Exact sparse input path: MinAtar observations are binary 10x10xC (400-1000 dims). The first torso/key dense layer as a gather-sum over active cells instead of a dense GEMM | est. 1.1-1.5x pixel tps (if the torso is significant) | rounding | M | PROPOSED |
| D6 | Batch the 17-env suite by obs/action shape group into vmapped programs | est. 2-5x suite wall | statistical | M | PROPOSED |
| D7 | Persistent compile cache everywhere (`compilecache.enable()` default in drivers) | ~4-6 s saved per (shape, process) | exact | S | PROPOSED (36/68 drivers lack it) |

## E. Continuous system (Brax)

| ID | Lever | Multiplier (metric) | Exactness | Effort | Status / evidence |
|---|---|---|---|---|---|
| E1 | Launch-minimal continuous replay + hoisting + epoch-0 hint | T4 kernels 3.1-3.5x fewer; CPU 1.2-1.6x | rounding | done | DONE |
| E2 | Overlap physics and learner: double-buffer two env batches so Brax steps batch k+1 while the learner updates on batch k | est. up to 1.5-1.9x end to end when physics and learner costs are comparable | statistical (one-rollout-stale policy) or exact (if split into independent halves) | M | PROPOSED |
| E3 | Brax backend choice (generalized -> positional/spring, or MJX) and physics substeps | est. 2-5x physics | **semantic** (env dynamics change) | S to try | PROPOSED (round-2 continuous lens measuring) |
| E4 | Larger env batch for Brax (physics scales well to B512+) with vmapped learner populations | est. 1.5-3x per GPU | statistical | S | PROPOSED |
| E5 | Port shared-QK to `rule_cont` (same pre/post-write read pair) | ~0-5% (round 1: fewer FLOPs, more bytes) | rounding | S | VERIFIED-plausible, low priority |

## F. Outer search: statistical and semantic levers (largest multipliers, need quality validation)

| ID | Lever | Multiplier (metric) | Exactness | Effort | Status / evidence |
|---|---|---|---|---|---|
| F1 | **Multi-fidelity / successive halving**: score the whole population at short K, few scen; promote the top half to longer K / more scen | est. 2-4x discovery GPU-hours at equal selection | statistical | M | PROPOSED (round-2 outer-search lens measuring rank correlation) |
| F2 | **Staged horizons for the long-horizon problem**: screen at K=50, then evaluate only elites at K=150-400 (the regime where inversion and pixel learning show) | est. 3-10x vs evaluating everyone at long K, which is the requirement the reports identify | statistical | M | PROPOSED |
| F3 | Mirrored (antithetic) sampling + common random numbers across members | est. 1.3-2x fewer generations for equal ranking noise | statistical | S | PROPOSED |
| F4 | Right-size scen x B per member from a measured noise decomposition | est. 1.5-3x if the current config over-samples | statistical | S | PROPOSED |
| F5 | Early-curve fitness prediction (late fitness predicted from the first part of the curve; truncate hopeless members) | est. 1.5-3x | statistical | M | PROPOSED |
| F6 | Gradient-guided search: truncated meta-gradients (`make_meta_step`, `inner_backprop`) as a CMA mean-shift prior or guided-ES subspace, instead of pure black box in D~hundreds of dims | est. 3-10x fewer evaluations (speculative; the oracle-bootstrap stage already shows gradients work for short horizons) | semantic | L | PROPOSED |
| F7 | Reuse evaluations across the 3-4 generations sharing a rotation window (importance mixing / sample reuse) | est. 1.2-1.5x | statistical | M | PROPOSED |

## G. Measurement and tooling (prerequisites)

| ID | Item | Status |
|---|---|---|
| G1 | `bench/perf_ab.py --platform cuda --batches 64,512,2048`: original vs branch on the T4 | DONE, run it first |
| G2 | `bench/perf_profile.py` on the T4 at discovery shapes, to find where real GPU time goes | DONE, run it |
| G3 | A discovery-throughput benchmark: time one CMA generation at production config (pop x scen x B x K) with a per-phase breakdown | PROPOSED (S); this is the metric everything above should be judged by |
| G4 | 4-seed curve-equivalence harness for statistical levers (B3, B5, D2, D6, E2, F*) | PROPOSED (S-M) |

---

## Composition (draft, est.)

Multipliers on independent phases multiply only where each is the bottleneck. Amdahl applies.
- **Exact/rounding-only stack on discovery evaluations per GPU-hour**, all estimates: A1+A2 (~1.3x),
  then A3+A6+A7 (~1.3-1.6x), then B1+B2+B4 (~2-4x at discovery width, more at small batch), then B3
  (~1.3x). That gives roughly **3-8x**, with B1 (megakernel) the single largest and riskiest item.
- **Plus statistical outer-search levers** F1+F2+F3+F4 (~4-15x fewer evaluations at long horizons).
  Composed: roughly **10-100x on discovery GPU-hours at the long horizons the program needs**. Most of the
  upper range comes from F2 (staged horizons) and F1 (multi-fidelity), and both need validation that the
  selected rules are no worse.
- **Benchmark suites**: D1+D3+D6+D4 give roughly **10-30x on suite wall time**, mostly exact, and are the
  cheapest wins to execute.

## Execution order (draft)

1. **Measure first** (G1, G2, G3 on the T4). Everything below is unmeasured on a GPU.
2. Cheap exact wins: D3, D7, A3, A7, A8, B4 flag test, B5/B6.
3. Statistical harness G4, then F3, F4, F1, F2 (largest multipliers).
4. Kernel program: B2, then B1, then B3, judged by G3 at discovery shapes.
5. Continuous: E4, E2, then E3 only if changed env dynamics are acceptable.
