# Throughput log

## Summary (branch claude/clever-ride-mwxu0k vs original 1d73ad4)
Cumulative, CPU, from `bench/perf_ab.py` (interleaved, same harness, base-vs-current quality check):

| workload | original tps | branch tps | speedup | quality |
|---|---|---|---|---|
| discrete B64 | 42.2k | 77.5k | **1.83x** | ok |
| discrete B256 | 44.0k | 70.1k | **1.59x** | ok |
| continuous B32 (cbandit+cmemory) | 20.6k | 25.5k | **1.23x** | ok |
| continuous B128 | 19.7k | 31.9k | **1.62x** | ok |
| eval_discovered, per repeat call | 4.1-5.5 s | 0.30-0.35 s | **~13x** | rounding |
| eval_pg, per repeat call | 2.4-2.7 s | 0.14-0.18 s | **~16x** | rounding |

T4-proxy kernel counts per inner step (launch-bound small-batch GPU regime) vs the original:
discrete 2650 -> 1057 (2.5x fewer), cbandit 6108 -> 1757 (3.5x), cmemory 6435 -> 2066 (3.1x).
Discrete FLOPs/transition -16% (1.419M -> 1.191M).
These CPU-side numbers were not re-run as a base-vs-branch A/B on a GPU (`python bench/perf_ab.py --platform cuda --rounds 3 --batches 64,512,2048` does that). The T4 measurements that do exist are in the next paragraph and §44–§61.

**On the T4 (Devin, §44–§61).** The hand-written tensor-core retrieval kernels (`ND_RETR_FUSED=dual`, `nanodisco/fused_retrieval_cuda.py`; mma.sync, online softmax in registers, NVRTC) are opt-in.
- **Discovery generation (pop 8):** 20.1 → 11.1 s/gen in fp32 with the split precision mode, **1.82x**, from interleaved same-session runs (§61 job 19). Pop 24: 51.9 → 27.2, **1.91x** (single same-session run, §61 job 20; was 1.70x at the old kernel defaults, §58). With the fp16 storage flags: 10.1 s/gen (1.97x). `perf_gate` quality PASS for both.
- **The read itself:** dual read 4.0–4.7x faster than XLA at fp32 split precision (error about 2e-5), 5.5–6.8x at fp16 (§61 defaults).
- Neutral at the small `perf_gate` shape.
- Remaining device time (§60): the dual kernel 23%, fp32 dense-layer GEMMs 36%, small fusions 39%.
- Turning it on by default for sm7x is an owner decision.

**End-to-end wall time, every workload (§34):** inner loop 1.5–1.66x, discovery 1.78x per generation (5.5x lower fixed cost on warm reruns), deploy benchmark 2.2x, final_validation 1.77x; physics-bound cont_evaluate and cont_bptt ≈1.0x.

Measured on CPU (4 vCPU shared cloud container, jax 0.12.1) with `bench/perf_gate.py` unless marked T4. Timing noise between identical runs is about ±30% (see `machine_drift`
and `ref_probe` in the gate output), so only speedups well above 1.5x are meaningful.

## Baseline (unmodified code)
- discrete (batch 16, 8 inner steps, horizon 20, rule v1): ~40-45k transitions/s
- continuous (batch 16, 8 inner steps x 2 epochs, cbandit+cmemory, geomean): ~15-20k transitions/s

Gate workload was changed to discrete batch 64 / continuous batch 32 after finding batch 16 is
dispatch-bound (throughput plateaus ~50k/s by B=64 on this CPU), then re-baselined on unmodified code.
A/B numbers below come from interleaved runs of baseline-worktree vs current code (the box drifts
by up to ±30% between runs, so single runs are not comparable).

## Profile (discrete, B=64, per inner step ~34 ms)
- apply_rule 17.4 ms, of which the two `retrieve` calls (attention over 512 slots) ~13.8 ms
- rollout fwd 3.8 ms; backward through the agent ~7 ms

## 1. Batch-major retrieval (`attend_fp32`, rule_episodic + rule_cont)
Same math, but queries are folded into one (B, T*A, K)x(B, K, M) batched GEMM instead of the
time-major `tbak,bmk->tbam` einsum. Microbench: 6.9 ms -> 3.1 ms per retrieve.
Whole gate (interleaved A/B, 3 pairs): discrete ~33-47k -> ~49-73k tps (~1.5x),
continuous ~19k -> ~20-25k tps (~1.2x). Quality fingerprint passes (rel tol 5e-3).
CPU only; the T4 effect is untested (the layout change should be neutral-to-positive there but needs a GPU check).

Measured fingerprint drift of change 1 vs the pre-change baseline: max rel diff 2.5e-6 on leaf norms,
<=6.4e-7 on continuous validation curves and inner losses (float rounding only). Note the discrete
`validation_fn` in the gate is a zero stub, so discrete quality is checked through final parameter and
memory norms, not a reward curve.

## 2. Scan unrolling (NEGATIVE, reverted)
`unroll=k` on the continuous rollout and replay GRU scans (ND_SCAN_UNROLL sweep, one gate run each,
continuous tps): k=1 25.9k, k=2 21.8k, k=4 19.9k, k=5 18.7k, k=10 15.0k. Monotonically worse on CPU
(bigger fused bodies, no loop-overhead win). Not committed.

## Where the remaining time goes (profile attribution, CPU)
Discrete, B=64 (~39 ms/step): retrieval QK+softmax fusions ~18% + AV GEMM ~8% + related mul/max ~10%;
the (T,B,A,301)-wide `pi_in` concat+dense ~11%; scan-output dynamic_update_slice ~5%.
Continuous, B=32 (~43 ms/step): sequential GRU scans (rollout + 2 epochs x fwd/bwd = ~100 loop
iterations per step) with loop bookkeeping ~29%, their dense dots/transposes ~20%, retrieval ~15%.

## Ideas not done (honest list)
- Split `pi_in` into per-block matmuls (rb-terms are per-(T,B) not per-action, avoids the 301-wide
  concat): estimated 5-8%, below this machine's noise floor so not verifiable with the gate.
- Reuse the pre-write QK similarities for the post-write read: only ~5% and not exactly
  equivalent because of the `+1e-6` mass epsilon.
- Anything giving order-of-magnitude gains (low-precision storage, fewer slots, top-k) changes
  semantics or is already recorded as negative in `rule_episodic.py`; GPU-specific work (tensor-core
  dtypes, kernel fusion) can't be profiled here.

---
# Round 2 (multi-agent search + adversarial verification)

Four analysis lenses (discrete rule / continuous loop / agent+optimizer+scan / system+GPU) each
prototyped candidates in isolated worktrees, and a separate verifier per lens tried to refute each
one (exactness, float64 references, reproduced counts). Only confirmed candidates are merged below.

## 3. T4-proxy kernel metric (measurement fix, no speedup)
`perf_counts.py` now lowers threefry unrolled, as CUDA does (bitwise-identical random bits). On CPU JAX
rolls it into a 5-trip while loop, and that was 81% of the old discrete "kernels/step". Bytes of in-place
dynamic-update-slice count only the update. Baseline of the original code under this metric
(`reports/throughput_counts_baseline_t4proxy.json`): discrete 2650 kernels/step, cbandit 6108, cmemory 6435.
All kernel numbers below use this metric.

## 4. Launch-minimal agent replay: only the GRU recurrence stays sequential (both systems)
Before: `value_and_grad` over a scan whose body was the entire agent forward, so autodiff put torso,
heads, z-mixing, memory keys and per-step weight-gradient accumulation (`dW += x^T dy`) inside both
the forward and the reverse sequential loop (~65 + ~49 kernels per timestep, discrete).
After (`agent.gru_scan`, `meta_train._rollout_then_grad`, `cont_train`):
- The rollout computes only what action sampling needs (torso, GRU cell, policy logits / Gaussian head).
- Everything non-recurrent (heads, z, keys, their backward, all weight gradients) runs as one batched
  (T*B)-row op after the scan.
- A custom VJP for the GRU sequence: the backward loop is 1 elementwise fusion + 1 GEMM per step, and
  dWh/dbh/dxp are single GEMMs outside the loop. It is seeded with the rollout's own hidden states
  (`hint`), so the replay forward recurrence is skipped (also for continuous epoch 0).
- RNG for the whole rollout is drawn in one batched call before the scan. Same keys, same bits:
  `categorical == argmax(gumbel + logits)` bitwise, and the continuous Gaussian noise is identical.
- Static zero loss weights (`y_cost=z_cost=0`) take their heads out of the backward pass (exact zero gradient).
- Adam skips frozen key leaves (exact given the `m == 0` invariant from `Adam.init`).
Only used when `inner_backprop=False` (all deploy/eval paths); the BPTT path is unchanged.

Exactness:
- Gate PASS.
- Separate float32 check of the non-gate paths (`scan_online_inner_updates_adam` with y/z costs on,
  `curve_loss`, and a meta-gradient w.r.t. all rule params through 3 inner steps).
  - Forward drift is <= 2.4e-6 relative.
  - Meta-gradient drift is <= 1.9e-3 relative. That equals the original code's own sensitivity to a
    1e-7 relative perturbation of the inputs (1.6e-3), so it is float32 conditioning, not a semantic change.
- The verifier's float64 run: final params agree to 1e-13, meta-grads to 1e-10, including mid-rollout
  resets, nonzero h0, epochs=3, and the hint path at second order.
- Continuous at epochs 0/1/3: <= 9e-7. `epochs=0` is guarded to keep the original no-update/NaN-loss behaviour.

| T4-proxy counts | kernels/step | bytes/trans | FLOPs/trans |
|---|---|---|---|
| discrete | 2646 -> **1063** (2.5x) | 108.8 -> 104.9 KB | 1.419 -> 1.468 M |
| cont cbandit | 6104 -> **1778** (3.4x) | 257 -> 201 KB | 2.850 -> 2.891 M |
| cont cmemory | 6431 -> **2087** (3.1x) | 258 -> 202 KB | 2.857 -> 2.898 M |

CPU interleaved A/B (3 pairs, same box): discrete 59.6-60.5k -> 74-88k tps (~1.3x); continuous
21.1-23.8k -> 23.7-28.3k (~1.15x, noisy). The CPU is not launch-bound, so these understate the T4 effect.
T4 expectation (reasoned, unmeasured): small-batch T4 is launch/latency-bound (240k tps at B64 =
5.3 ms per inner step), so about 1.3-2x at B64 discrete and 1.5-2.5x for the continuous loop on
procedural envs; ~0-5% at B512+. Brax end-to-end is physics-bound, so less.

## 5. Discrete retrieval: one shared QK GEMM for both reads, block-decomposed pi_in
`apply_rule` reads memory twice (pre-write and post-write) with the same T*A=80 queries per lane, against
slot tables that differ only in the T written rows. Changes (`rule_episodic.py`, each has an `ND_*` env toggle
for A/B on a GPU):
- `ND_SHARED_QK` / `ND_SIM_SCATTER`: the (B,M,Q) similarity GEMM is computed once. After the first read,
  only the T written rows are patched in place with a (B,T,Q) GEMM (4% of a QK).
  `optimization_barrier`s order the patch after the first read and the slot-key scatter after the QK GEMM,
  so XLA updates in place instead of copying (B,M,K)/(B,M,Q) buffers.
  The mass term is recomputed, not reused, because log(decay*m+1e-6) != log(decay)+log(m+1e-6).
- `conf = 1/Z` replaces `max(softmax)`. It is exactly equal: the arg-max slot's shifted exponent is
  exp(0)=1, the gradient matches too (smax is differentiated), and one (B,Q,M) reduction is dropped.
  The normalisation is applied after AV ((e@V)/Z).
- `ND_TEMP_IN_QUERY`: temp scales the (B,Q,K) queries, not the (B,Q,M) scores.
- `ND_PI_BLOCK`: the per-(T,B) rb / taken*rb / (1-taken)*rb rows of `pi_in` become one (T,B,R)x(R,3R) GEMM
  plus a select (taken is one-hot). `pi_mem` and `val_read` ride along as two extra output columns of
  the action-feature GEMM. This removes the (T,B,A,301) and (T,B,A,134) concats.
- `ND_WRITE_KEY_GATHER`: the write key is gathered from the already-computed query rows.
- `ND_TOP2_NOSORT`: the top-2 margin uses argmax+mask, not a sort. Values are identical, including ties.
Fallbacks keep the original path for TOPK, ITER_READS>1, ACCUM_WRITE and fp16/bf16 storage.

Exactness: gate PASS. Non-gate paths vs the previous commit: forward <= 7.8e-6 relative, meta-gradients
w.r.t. rule params <= 9.1e-4 (noise floor 1.6e-3, see section 4). The verifier also checked ptr wraparound,
exact score ties, tiny masses and temp=e^5, and against float64 the new path is closer than the old one.

Counts (T4 proxy, discrete): FLOPs/trans 1.468M -> **1.191M (-19%)**, bytes 104.9 -> 95.5 KB, kernels 1063 -> 1057.
CPU interleaved A/B (3 pairs): discrete 49-70k -> 69-74k tps (per-pair 1.40x / 1.19x / 1.06x). The verifier's
CPU-time A/B was 1.28-1.31x. The unchanged continuous workload in the same runs moved 0.92-0.99x (noise reference).
T4 expectation: ~1.0x at B64 (launch-bound, kernel count unchanged), ~1.1-1.2x at B512-B2048
(FLOP/bandwidth-bound plateau: -25% retrieval GEMM FLOPs, one fewer (B,80,512) write, no B*M*K slot-key copies).

Considered and NOT merged:
- Fresh-memory slot windows (verified exact). They run the first ~M/(T+1) inner steps on a shrinking slot
  window: 1.5x on the 4-step gate, only ~1.1x at K=30 and ~1.04x at K=150. The cost is a ~5x larger
  compile for the discrete scan, and compile time already dominates eval drivers (section 6).
- Static-zero-cost loss-term elision: `runtime.py` logs `y_loss`/`z_loss`, so it would change
  diagnostics. Its backward saving is already captured by section 4's head pruning.

## 6. Evaluation drivers: compile once, not once per call (biggest wall-clock win for real runs)
`eval_discovered` (used by 30 driver scripts) ran an eager `lax.scan` over closures that were rebuilt every
call, with env arrays and seeds baked in as constants, so **every seed and env re-traced and re-compiled**
the whole inner-training program. `eval_pg` jitted a fresh lambda per call (same effect) and then ran
validation eagerly, op by op, in a Python loop.
Now both are module-level `jax.jit` programs:
- Env arrays, qtab/vtab, rule/agent params, lr and seed are arguments.
- Python scalars (`horizon`, `num_actions`, rule flags) stay static via `_split_static`, so Python
  control flow keeps its concrete values.
- `eval_pg` validation runs inside the program (`lax.map` over the checkpoint rows).

CPU, B32, K=30, 2 seeds x 2 calls each, same process:

| | first call | every later call (other seeds/envs of the same shape) |
|---|---|---|
| eval_discovered (det+stoch) | 7.4 s -> 5.8 s | 4.1-5.5 s -> **0.30-0.35 s (~13x)** |
| eval_pg | 9.4 s -> 4.4 s | 2.4-2.7 s -> **0.14-0.18 s (~16x)** |

det and stoch envs have the same structure, so they share one executable.
Values: identical NaN pattern. Curves agree to <= 1e-7 relative except one greedy-modal-regret entry,
2.5e-4, which is an argmax near-tie in one validation state flipping under float rounding. eval_pg rows agree to <= 4.8e-7.
T4 expectation: larger than on CPU. GPU compile plus autotune for this program is seconds, while a B32
K150 run executes in ~1 s, so suites of many short evaluations (final_validation: 18 calls over 6 shapes)
should speed up several-fold end to end. `nanodisco.compilecache.enable()` can additionally share
executables across processes.

## 7. `bench/perf_ab.py`: hardware-agnostic A/B, for checking this on the T4
It checks out the pre-optimization commit (1d73ad4) as a temporary worktree and runs the same harness
(this branch's `perf_gate.py`) against both trees, alternating. It reports median transitions/s per batch
size and a base-vs-current quality check on that same hardware. On GPU it sets
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.1` and runs one process at a time. It cleans up its worktree and leaves
no processes running.

    python bench/perf_ab.py --platform cuda --rounds 3 --batches 64,512,2048

Cumulative result on this 4-vCPU box (2 rounds, B64 discrete / B32 continuous):
`PERF_AB B64 quality=ok discrete 43369->85037 (1.96x) continuous(B32) 20031->28048 (1.40x)`.

## 8. `eval_discovered_many`: independent eval runs as one vmapped program
Seeds/envs of one kind are stacked and the whole inner-training program is vmapped. Each run keeps its own
agent copy, memory and RNG, so it is the same computation as separate `eval_discovered` calls; batching only
changes float summation order. `bench/final_validation.py` now runs its three seeds per kind this way
(smoke-tested at K=12).
CPU, stoch, K=60, 3 seeds: sequential 1.80-2.39 s vs vmapped 1.61-2.03 s (~1.15x; 4 cores are already
busy at B32). Curves: identical NaN pattern, final-row max relative diff 2e-3. That is chaotic float drift
over 60 training steps, not a systematic change.
T4 expectation (unmeasured): B32 single runs sit deep in the launch-bound regime (240k tps at B64 vs
454k at B2048), so batching 3-18 runs per launch should approach the plateau, ~1.5-2x execution on top of
section 6.

## 9. Continuous: zero-cost heads cut from the replay backward (small)
With static `y_cost=z_cost=0` (cont_validate, perf_gate), the y/z replay outputs get `stop_gradient`, so XLA
drops their backward chain, including the z_mix einsum. Loss values and logged metrics are unchanged.
Kernels/step cbandit 1778 -> 1757, cmemory 2087 -> 2066; bytes -1.7%. Gate PASS. ~1% (below timing noise).
(`perf_gate --only` now compares only the workloads it ran.)

## 10. Compile-once continuous validation curves (NEGATIVE on this workload, not merged)
I tried building the procedural continuous env inside a jitted program from a traced seed
(`make_procedural` is pure JAX), with seeds vmapped. Rounding-level identical curves (<= 1.3e-6).
CPU, B64, K=16, cmemory: old `curve_on_env` 13.6 s first / 3.4 s per later seed; new 11.3 s for 2 seeds
compiled, then 1.3 s for 2 more seeds (0.65 s/seed, ~5x on reuse). But the vmapped program compiles
~3x slower, and `cont_validate` runs each kind with only 2 seeds once per process. The full battery
was 40.0 s vs 39.4 s, so no net win. It would only pay off for sweeps that reuse one shape many times.

## 11. Tooling for the T4 round
- `bench/perf_profile.py --workload {discrete,cbandit,cmemory} [--batch N]`: profiles one gate workload
  and prints the top ops by device time, attributed via HLO `op_name`. Runs on CPU or GPU, with mem fraction 0.1.
- `bench/perf_ab.py --xla-flags '...'`: applies XLA flags to the current tree only, e.g. GPU command
  buffers / CUDA graphs over the scan loops
  (`--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL`). Use `--base HEAD` to isolate a flag's effect.
Current CPU discrete profile (B64): AV GEMMs 12%, softmax sum/max reductions over M 18% (strided in the
(B,M,Q) layout on CPU; neutral on GPU), QK 6%, agent dense layers ~15%.

## 12. INT stack applied to the branch (19 commits, 193d9b3..504c3da)
This section records the integrated stack from `reports/prototypes/INT/series`, applied with `git am` one commit at a time. The layers are:
- P1a groups/CMA engine;
- LL2 P1–P6 (env-RNG hoist, validation hoist, GRU backward broadcast, unroll, eval_pg, drivers);
- LL1 1–4 (WKQ, COLSCATTER, NOV-from-sim, opt-in PROJ_READ);
- LL4 1–7 (activation/memory work in the continuous path);
- P5 (opt-in physics solver modes; the default path is exact).

Each commit title carries its class: exact / rounding / opt-in (default path exact).

**Verification on the branch.**
- `perf_gate --quality-only` PASS after commits 0007, 0011 and 0019.
- Tree hashes `HEAD:nanodisco` 8b0f7a5b… and `HEAD:bench` e275179e… equal the INT build tree. The tiny adversarial CMA check (`bench/check_cma_bitwise.py`) was run on that same tree:
  - defaults: final rule sha f7e45a77…, identical to base; hist[0] differs by 2e-8 (rounding, COLSCATTER);
  - `ND_SIM_COLSCATTER=0 ND_NOV_FROM_SIM=0`: fully bitwise.
- Rounding-class caveats, all within the training-noise rule:
  - P1a train_keys-subset popfits drift by ≤6.4e-5;
  - COLSCATTER can flip a near-tied greedy argmax (3.7e-3 on one disc_v1 row).

**Measured, CPU (this 4-vCPU box).**
- Method: each tree's own `perf_gate.py --quick`, base 8ef2c68 vs 504c3da, 3 alternating rounds, B64 discrete / B32 continuous.
  - `perf_ab.py` cannot run this pair: the INT harness uses `mdps.Stepper`, which the base does not have. That is why each tree ran its own harness.

| workload | base tps (median) | INT tps (median) | speedup (median) | paired per-round |
|---|---|---|---|---|
| discrete B64 | 91.3k | 93.6k | **1.025x** | 1.05 / 0.95 / 1.14 (noisy) |
| continuous B32 | 33.9k | 37.0k | **1.092x** | 1.11 / 1.09 / 1.04 |

INT/PERF's quiet-round numbers for the same stack were +8.3% discrete and +8.3% continuous. On this box the discrete figure is inside run-to-run noise.

**Measured in the prototype stage (`reports/prototypes/INT/PERF.md`).**
- T4-proxy kernels per inner step:
  - discrete −24.6% (gate B64), 1057 → 797;
  - production v10 B24/1024 slots −25.6%, 1028 → 765.
- Continuous cmemory B32: bytes per transition −19.2%, FLOPs per transition −6.8%, kernels −4.5%.
- Groups CMA: −15% s/gen at the tiny config. Phase-2 compile −70% (21.3 → 6.3 s) with the persistent cache.
- Cold compile +9% (one-time per program shape).

**Expected on a T4 (unmeasured).** The small-batch GPU regime is launch-bound, so the −25% kernel count is the relevant number. The estimate is roughly 1.2–1.5x per inner step at discovery shapes. Confirm it with `perf_ab.py --platform cuda` and `bench/t4_confirm.py` (roadmap §6).

## 13. Persistent compile cache on by default for groups CMA (LL3 PATCH2)
`compilecache.enable_if_unset()` is now called at the top of `cma_refine_groups`.
- It respects a cache dir the caller has already configured. `ND_COMPILE_CACHE=0` opts out and `ND_COMPILE_CACHE_DIR` sets the location.
- `enable()` also re-arms JAX's "cache unused" latch when something was compiled before the cache was enabled. Otherwise the cache would be silently off for the whole run.
- Class: exact. A cached executable is the serialized result of the identical compilation.

**Verification.** `bench/check_cma_bitwise.py` was run cold (empty cache dir), warm (195 entries) and with `ND_COMPILE_CACHE=0`. All three give sha f7e45a77… and identical hist/best, the same as §12.

**Measured, CPU (tiny adversarial CMA, end-to-end process wall time):**

| run | wall |
|---|---|
| cold (cache empty) | 64 s |
| warm (restart, cache hit) | 15 s (**4.3x**) |
| cache off | 69 s |

The box was shared with a concurrent fingerprint run, so treat absolute times as approximate. LL3 measured restart 158 → 47 s at its production-like config. With §12's P1a cache-stable programs, phase-2 compile drops a further −70%. Effect on waves: restarts, phase changes and new train_keys reuse compiled programs instead of recompiling about 16 large programs.

## 14. Vectorized env construction (LL3 PATCH3) + tooling determinism check
**Change.** `make_group_batch` and `make_envbatch` build one-hot transition tensors with `np.put_along_axis` instead of a B·S·A Python loop. `make_envbatch` also calls `q_tables` once per env; it used to be called twice. Class: exact.

**Verification.**
- A unit check of the one-hot helper against the old loop: byte-identical at (4,16,4), (24,12,2) and (8,160,8).
- `bench/fingerprint.py --parts groups,cma`: bitwise vs the pre-patch tree.
- `bench/check_cma_bitwise.py`: sha f7e45a77…, hist unchanged.
- Determinism of the tooling (§12): `bench/fingerprint.py`, all 8 parts, run twice in separate processes. Result: 8/8 bitwise.

**Measured, CPU.** Building 3 rotations × 7 groups (scen 6, B24, production shape) takes 2.41 s on base 8ef2c68 and 2.04 s here (**1.18x**). This is host time per env rotation in groups CMA, so it is small next to generation time. LL3 measured 1.37 → 1.25 s per rotation.

## 15. Groups CMA: env batches built once per rotation (LL3 C2, re-ported onto INT)
**Change.** `build_gen_envs(gen)` is a pure function of `rotate = gen // rotate_every`, so the result is now cached for the current rotation. The cache holds one entry and is cleared when the rotation changes. Before this, every generation rebuilt identical batches: host numpy, `q_tables` and the H2D copies. Callers only read the arrays. Class: exact.

**Verification.** A 5-generation groups CMA run with `rotate_every=2`, which crosses two rotation boundaries (adversarial, catch on, 2 groups, pop 6, K10, seed 3, cache off). Pre- vs post-change, hist and best agree as float hex, and the final rule/best_rule sha is identical (48fdee57…).

**Effect.** It saves (rotate_every−1)/rotate_every of the env builds. At production shape (7 groups, scen 6, B24) one rotation's build is ≈0.68 s of host time (§14). With the default `rotate_every=3` that is ≈0.45 s per generation. This figure is derived, not timed end to end; LL3 measured ≈0.16 s/gen at its config. The saving is small next to a T4 generation, but it is on the critical path between generations.

## 16. Wave adoption gate tooling (P1c): `bench/wave_gate.py`, `bench/validation_server.py`, `bench/gate_adopt.sh`
**What it adds.** A fail-closed adoption gate: a wave's best rule is adopted only if it beats its incumbent on fresh, CRN-paired held-out cells. The design is 5 groups × 6 families, K150, B24, with O'Brien-Fleming looks, futility stops and an optional catch veto. It is tooling only: library code is untouched.
- The production launcher edit from the prototype (`round11_launcher.sh` routing the round-11 seed through `gate_adopt.sh`) is **not** applied. Changing wave orchestration is the owner's call. The roadmap's two-stage gate (§3.6: R27's cheap K50 all-group rule, then this K150 gate) is the recommended usage.

**Verification.**
- `perf_gate`/fingerprints are unaffected, because no library file changed.
- Smoke run on this (INT) tree:

  ```
  wave_gate.py checkpoints/round11_wave.pkl --contrast-dir 1 --groups base16,fewact --K 20 --looks 1 --reps-per-look 1 --catch 0
  ```

  Result: 12 paired units, delta −0.031 [−0.110, +0.037], REJECT, 28 s on CPU. This agrees with P1c's full-scale round-11 REJECT. Full-scale ACCEPT/REJECT reproduction (keyema / round11) is on the T4 checklist.

**Throughput relevance.** None directly. The gate stops compute from being spent chaining on non-improvements: R3b found ≈12% of wave-hours gave a real gain.

## 17. Benchmark: protocol A (opt-in) + measurement bug fixes (B1)
**Changes.**
- `bench/protocol_a.py` and `bench/protocol_a_run.py` add protocol A, which is opt-in. It covers live envs, Neyman seed allocation, paired fresh seeds per round (CRN) and fresh eval keys.
- `final_bench` / `gen_final_table` / `nanodisco_pixel_bench` fixes:
  - **Bug 5 (synced timer):** `run_bench` now blocks on results before stopping the timer. The old timer measured roughly dispatch only and **inflated `tput` about 2.8x** at bench size. Historical `tput` fields are affected; `wall` is not.
  - **Bug 6 (arch-flag leak):** `rule_episodic.apply_artifact_arch` restores the previous artifact's `CONTRAST_DIR` / `ND_DIRSCALE` before applying the next. Flags from one artifact can no longer leak into the next one benched in the same process. A single-artifact process is unchanged.
  - `pixelenvs.make_env` raises a loud, attributable error for envs that gymnax lacks, instead of dropping them.
  - `make_probe_eval(eval_seed=999)` default is the legacy key.

**Verification (on this INT tree, pre vs post).**
- Default `final_bench` subset (Catch + DeepSea, v10, 1 seed, K400, wall/tput stripped): canonical JSON sha 7555b46e… on both. This is the default-path byte identity.
- `gen_final_table` stdout is byte-identical for all 8 tags (onfinal, t5full, v11exp, v7base, v7f, v8r, v8s5, v9).
- Bug-6 check (Catch, 60 steps, after a CONTRAST_DIR artifact):

  | | sequenced run | fresh run |
  |---|---|---|
  | pre | ≠ fresh; flag leaked True | False |
  | post | == fresh == pre-fresh (byte-identical) | flag False |

**Throughput relevance.** These are measurement fixes. Pre-fix suite `tput` figures should not be compared with post-fix ones. Under R23's analysis, protocol A buys ≈2.0x equal-power bench GPU time (modelled from CPU variance; to be confirmed on the T4, roadmap §6).

## 18. Compile-once benchmark suite (P6), hand-merged with B1
**Change.**
- The new `nanodisco/suite.py` runs `final_bench` / `pixel_multiseed` as one compiled program per (env shape, rule). The rule and per-env data tables (e.g. MNISTBandit's ~47 MB of images) become jit **arguments** instead of HLO constants, and seeds reuse the executable.
- `pixelenvs.make_env` gains `reset_cond` (batch-level `lax.cond` auto-reset, bitwise; "auto" disables it for the rk4 classic-control envs) and exposes `tables`/`bind`.
- `meta_train`/`deploy` get un-jitted bodies for embedding.
- `ND_LEGACY_BENCH=1` restores the original per-seed loop. `ND_SUITE_FAST=1` is the non-exact, GPU-oriented vmapped-seeds path (opt-in).
- Merge with B1 (`pixelenvs.py`): P6's `make_env` signature keeps B1's loud gymnax error. `make_probe_eval`/`probe_eval_fn` keep B1's `eval_seed=999` default and pass it through.

**Verification (this tree).**
- `final_bench` on Catch, DeepSea, Breakout-MinAtar and MNISTBandit, v10, 2 seeds: the default suite path and `ND_LEGACY_BENCH=1` give an **identical** canonical JSON sha 960d5562… (all final/peak values).
- `check_cma_bitwise` sha f7e45a77… (meta_train touched, defaults unchanged).
- `perf_gate --quality-only` PASS.
- P6's own check on 9d056a9: 42/42 (env, seed) curves bitwise and 0/42 final/peak mismatches.

**Measured.**
- P6 prototype, CPU: full-suite wall **1.53–2.45x**, from compile reuse across seeds and smaller HLO.
- This merge: 103.4 s (suite) vs 94.6 s (legacy) on the 4-env × 2-seed subset. That timing is **inconclusive**: it ran while two other verification jobs were using the 4 vCPUs, and 2 seeds per env gives little compile reuse. Re-time on a quiet box or the T4 with 3 seeds on the full suite (roadmap §6).

## 19. T4 confirmation script (T4P) + CPU smoke
**What it is.** `bench/t4_confirm.py`: one command that runs 17 GPU-only checks (≈89 T4-min). Each runs in its own subprocess with mem fraction ≤0.1 and appends a JSON record.

**Defaults changed to match the roadmap (§5 step 14):**
- `T4C_PROJ_DIM=34`. PROJ_READ is a silent no-op unless proj_dim = rank+2, so the prototype's default of 16 would have timed nothing.
- `T4C_UNROLL_VALUES=1,4`.
- `T4C_DISCO_NEW_KW={"exact_engine": false}`: compares INT's default engine with the legacy engine.

**Bug fixed.** The disco trace comparison crashed on dict entries. It now compares the entries recursively and treats a hist max-abs diff ≤1e-6 as rounding-class PASS.

**CPU smoke (`all --quick`, this tree): 0 FAIL after the fix.**
- baseline PASS.
- disco PASS: default vs legacy engine hist max-abs 0.0; `batch_val_evals` max-abs 2.4e-8.
- INFO-only flag/XLA rows: on CPU these timings are not meaningful, and the XLA GPU flags are no-ops there.
- SKIP rows: ND_SINGLE_READ and ND_GLUE_BLOCK (patches not landed); MinAtar fast path; exact_auc.
- brax INFO.

## 20. R30: CE planning over inferred states (`ND_CE_PLAN`, opt-in, default off)
**What it is.** A rule-architecture lever, not a throughput item. It is logged here because it is the largest *effective-throughput* gain measured: for a given wall time, the inner learner reaches much lower regret.

With the flag on, `apply_rule` does the following, using only `agent_out["key"]`:
1. Leader-clusters each lane's EMA-centred key into ≤64 slots (θ = 0.9).
2. Keeps per-lane transition counts and mean rewards over those slots.
3. Runs 20 sweeps of discounted value iteration.
4. Adds `ce_alpha·standardize_a(Q)` to `pi`.

Details are in `reports/prototypes/R30/`. The sender's patch did not apply on INT and was hand-ported.

**Exactness.**
- Flag off: `check_cma_bitwise` sha f7e45a77 (identical to INT defaults); `perf_gate --quality-only` PASS.
- Flag on with α = 0: bitwise-identical to flag off.

**Effect (CPU, this tree).** Fresh agents, K150, B16, 3 held-out scenarios, final modal regret:

| group | off | α=3 | ratio |
|---|---|---|---|
| base16 | 1.032 | 0.540 | ×0.52 |
| hidim | 1.860 | 1.097 | ×0.59 |

The R30 agent ran larger samples. At α=3:
- base16 ×0.47, hidim ×0.33, fewact ×0.20;
- K300 ×0.36, manyact ×0.63;
- biglong ×0.61 (deterministic only).

**Cost.**
- +2.4% of retrieval FLOPs.
- CPU wall time per inner step ×1.00–1.21.
- Throughput in transitions/s is essentially unchanged; regret at fixed K drops 1.6–5×.

**Not yet tested.**
- pixel/catch/noisy observations.
- Stochastic biglong at α=3 (≈0 gain there).
- CMA co-adaptation of `ce_alpha`.
- T4 latency.

Turning the flag on in production is the owner's decision.

## 21. N1: reduced-precision retrieval emulation flags (applied, defaults exact)
**What it is.** `reports/prototypes/N1/N1_on_INT.diff`, a hand-merge onto INT's COLSCATTER block, applied after R30. It adds three flags:
- `ND_RETR_DTYPE` = fp32 | bf16 | fp16: GEMM inputs pass through `lax.reduce_precision`; accumulation stays fp32.
- `ND_RETR_ACC=half`: fp16 accumulator.
- `ND_SLOT_DTYPE`: half-precision slot storage.

This is the numerics precondition for a T4 fp16 tensor-core retrieval kernel.

**Checks on this tree (CPU).**
- Defaults: `check_cma_bitwise` sha f7e45a77, unchanged.
- `ND_RETR_DTYPE=fp16`: finite, sha 0f8edb18. Same result as the pre-merge check.
- `perf_gate --quality-only` PASS.
- R30 flag-on repro (base16, α=3) is unchanged: 0.5402.

**Quality evidence.** From the N1 agent: all modes pass TOST at ±25% seed SD (20 cells × 12 seeds).

**Speed.** 1.0x on CPU, which is expected: these flags emulate numerics only. The speedup requires the hand-written CUDA kernel (roadmap §6).

## 22. S3-2: lineage provenance (`ND_SNAPSHOT_META`, `load_parent`), applied; default path exact
**What it is.** A rebase onto INT (`reports/prototypes/S3-2/S3-2_on_INT.diff`, 3-way merge by a subagent).
- With `ND_SNAPSHOT_META=1`, snapshots record the flags, kwargs and git state that produced them.
- `nanodisco.lineage.load_parent` refuses parents that are ungated, REJECTed, NULL, or legacy-without-flags. That is the "chain only on ACCEPT" half of roadmap D2.
- Rebase addition: `ND_COMPILE_CACHE*` and `ND_PREWARM_THREADS` are classed as non-semantic env, so loading a parent neither clears nor overrides cache settings.

**Checks.**
- Coordinator: `check_cma_bitwise` sha f7e45a77 with flag off and with `ND_SNAPSHOT_META=1`; `perf_gate --quality-only` PASS; `roundtrip_test.py` unit part all 19 PASS.
- Subagent:
  - groups and `cma_refine` snapshots are file-byte identical to HEAD with the flag off;
  - with the flag on, the only change is the added `meta`;
  - replay from meta is byte-identical to HEAD;
  - the `apply=False` negative control differs, as expected.
- `harness.py` and `compare.py` are now archived alongside the patch.

**Speed.** 1.0x: safety and provenance tooling.

## 23. S4-0: CMA checkpoint/resume + per-generation diagnostics, applied; default path exact
**What it is.** `reports/prototypes/S4-0/S4-0_on_INT_after_S3-2.diff` adds three opt-in kwargs to `cma_refine_groups`:
- `save_cma_state` and `resume_state`: exact mid-run checkpoint and resume.
- `diag`: an evaluation DB, per-term reliability, σ vs a null-CSA σ, and a split-half ridge gradient.

This is roadmap D6. Rebase note: the diag fitness twin is wrapped in INT's `_program`, so `exact_engine=False` stays on its legacy path.

**Checks.**
- Coordinator:
  - `check_cma_bitwise` sha f7e45a77; `perf_gate --quality-only` PASS.
  - A legacy-kwargs 6-gen run (pop 6, 3 groups + catch, adversarial) is BITWISE_IDENTICAL to a diag + save_state run of 3 gens followed by a resume to gen 6. Final σ 0.07608309458906554, best −0.8917922526597977.
- Subagent: also bitwise for time_limit stop + resume, for `exact_engine=False` and `batch_val_evals=True` resumes, and for `ND_SNAPSHOT_META` + resume. Diag records survive resume; 29 keys checked.

**Speed.** 1.0x by default; diag is host-side only. Resume lets preempted waves continue without recomputation.

**Not yet done.**
- The 2-gen GPU bitwise check of diag mode.
- Resume validates only D (no seed or config check).
- `sigma_null` assumes σ0 = 0.08.

## 24. R30 wiring: `ce_memconfig` + deploy-side call sites
**What it is.**
- `rule_episodic.ce_memconfig(agent_params, num_actions)` returns the `initial_memory` kwargs that enable the CE planner, or `{}` when `ND_CE_PLAN` is off.
- It refuses key_mode-1 agents. Their key is `[obs|act]`, so the planner would cluster the state-free action half.
- It is wired into `deploy.make_inner_trainer`, `suite._seed_inputs` and `bench/nanodisco_pixel_bench.run_bench`, so `final_bench`/`run_suite` evaluate with CE when the flag is on.
- `ND_CE_ALPHA` sets α when the rule params have no `ce_alpha`. The default was 1.0 here and changed to 3.0 after R31 (§32).

**Checks.**
- Flag off: CMA sha f7e45a77; the deploy and bench code paths are unchanged (the helper returns `{}`).
- Flag on: the suite runs end to end (Breakout-MinAtar, 100 steps, 2 seeds: 0.033 off vs 0.030 on). This is a smoke test only; the deployment A/B is §25.

Discovery-side wiring (blackbox_groups, `ce_alpha` in the CMA vector) is not done yet.

## 25. R30 wiring, discovery side: per-group CE memory + `ce_alpha` as an opt-in CMA key
**What it is.**
- `rule_episodic.ce_extend_memory(mem, B, agent, A)` adds zeroed CE leaves to the memory shared across groups. Groups differ in action count, so this is done per group: the MDP groups, catch, and pixel groups each get their own.
- `cma_refine_groups` applies it to every fitness program. When `ND_CE_PLAN` is off it is the identity.
- `SCALAR_DEFAULTS["ce_alpha"]` = `ND_CE_ALPHA`. Pass `train_keys=HEAD_KEYS + ("ce_alpha",)` and CMA co-adapts α with the heads.

**Checks** (tiny adversarial groups CMA, `check_cma_bitwise` config):

| run | hist | sha |
|---|---|---|
| flag off | −1.0617 / −1.0527 / −1.0268 | f7e45a77 (unchanged) |
| `ND_CE_PLAN=1 ND_CE_ALPHA=0` | identical to flag off | f7e45a77 (planner adds 0·Q) |
| `ND_CE_PLAN=1`, α=1 | −1.0396 / −1.0580 / −1.0704 | 9ae9fe07 |

- With α=1 the run is finite and differs from flag off, as expected.
- `ce_alpha` in `train_keys` (α0 = 3) runs, and α moves to 2.83 after 3 gens.
- At this 3-generation tiny scale the hist is not evidence for or against CE.

**Open (owner decision).** A rule trained with CE carries `ce_alpha`, but `apply_artifact_arch` does not yet switch `ND_CE_PLAN` on for such artifacts. Until then, deploy them with `ND_CE_PLAN=1` set explicitly. S3-2 meta records `CE_PLAN` among the module flags, so `load_parent` restores it.

## 26. Roadmap step 15: `ND_PROJ_READ` raises on a mismatched `proj_dim`
**What changed.** `initial_memory(proj_dim=...)` allocates the slot projection cache, and PROJ_READ needs `proj_dim == rule rank + 2`. Before this change, a wrong width made PROJ_READ silently fall back to the plain read; T4P's first draft (proj_dim 16) would have timed nothing. It now raises `ValueError` at trace time.

**Checks.**
- Default memory has no `slot_proj`, so the default path is unchanged: CMA sha f7e45a77, `perf_gate --quality-only` PASS.
- T4P `flag:ND_PROJ_READ --quick`: proj_dim 34 runs (0.996x on CPU); proj_dim 16 now fails loudly.

**Speed.** 1.0x. This is a guard against measuring a no-op on the T4.

## 27. M1: objective fixes (P1b) + fidelity allocation (P2), rebased onto INT; defaults exact
**What it is.** `reports/prototypes/M1/M1_on_INT.diff` (sha 39dff80f…), hand-merged by a subagent onto ce162c4. On top of it is one coordinator fix: M1's segment/SH carry init now routes memory through `_with_ce`; without it, `ND_CE_PLAN` would silently do nothing on that path.

All of the following are opt-in kwargs on `cma_refine_groups`:
- **Objective (D1):** `late_mode`, `term_norm` (frozen gen-0 scaling through a shared `norm_combine`/`val_combine`), `family_rotation`, `agent_init="per_scenario"`, `adv_scale_invariant`. The shared helpers live in `nanodisco/discovery/objective.py`.
- **Fidelity (P2):** `train_scen_per_group`, `train_inner_steps`, `sh_schedule`/`sh_chunk` (successive halving with exact segment resume), `guard_every`, `term_reliability`.
- **`meta_train`:** `step_offset`/`total_steps`.

`round11_wave.py` changes:
- `include_catch` can now be overridden from the `NANODISCO_FIDELITY` JSON (default True).
- The K50 `sh_schedule` example is removed, since R24/R27 refute K50 on trained groups.

New M1 state (`adv_ref`, `term_spread`, `val_scale`, `last_rel`) is saved and restored by S4-0 resume when it is set; with defaults nothing is added.

**Checks.**
- **Coordinator:**
  - CMA sha f7e45a77 with defaults, and again with `ND_CE_PLAN=1 ND_CE_ALPHA=0`.
  - `perf_gate --quality-only` PASS.
  - `tiny_wave.py`, HEAD vs patched: defaults sha d88a3b87 and no-catch 5e6fa4fd are bitwise equal (hist and best).
  - P1b combo sha dd39b24e, matching the subagent's value.
  - SH segment path + `agent_init=per_scenario`: CE off 702ce940, CE on 140b2731. Finite, and the planner is active.
- **Subagent:**
  - P1b combo and combo-no-catch are deterministic across two runs.
  - Combo with resume (3 gens vs 2 → resume → 3) is bitwise.
  - `diag` with defaults stays f7e45a77.
  - A round11_wave smoke run with all 7 groups and `include_catch=false` completed.
- **Independent 2-lens review:** see the follow-up note below this entry.

**Caveats.**
- The pre-INT M1 reference shas (55481a9b/0b16d06b/a3f79fcd) do not reproduce on this machine even from the unmodified old M1 tree. They are environment-specific, so the meaningful check is HEAD vs patched on the same machine, which passes.
- The subagent reports, and I have not re-checked, that with `exact_engine=False` and the noisy/sparse families moved by `family_rotation` into hidim, INT gives the same sha as pre-INT but hist differs at ~1e-4 relative from gen 1. If true, INT's "exact" claim is rounding-level for those families inside vmapped group programs.
- `term_norm` divides by the gen-0 population spread, so small fitness differences appear magnified in hist; selection is unaffected.

**Speed.** 1.0x by default. P2/SH allocation was 0.90x and catch averaging 0.85x in M1 (§3.7), so neither should be switched on. The value here is D1: proxy selection validity rises from ≈0 to 0.34.

**Production.** Turning on the combo, or `include_catch=false`, is the owner's decision.

## 28. Opt-in non-compensatory group aggregator (`group_agg`, R29 follow-up); defaults exact
**Why.** R29 showed the search proxy *sees* the hidim loss. The uniform z-mean across groups then lets four improving groups outvote it, so hidim regresses at every σ: +4/+9/+15%.

**What changed.** `cma_refine_groups(group_agg="softmin"|"min", group_agg_temp=T)`, implemented by `objective.aggregate_terms`:
- softmin: per candidate, `−T·log Σ_g w_g·exp(−z_g/T)` over the `term_norm`-standardised terms.
- T → ∞ gives the weighted mean; T → 0 gives the min over groups with w_g > 0.
- Applied in `norm_combine`, so it covers the default path and the SH segment path. Adversarial and reliability weights become the w_g.
- Requires `term_norm`; asserted.
- The single-candidate center/elite `val_combine` stays the weighted mean.
- Recorded in S3-2 objective flags. It is passed through by the round11 `NANODISCO_FIDELITY` JSON.

**Unit checks.**
- softmin at T = 1e3 equals the mean (max diff 1.3e-3); at T = 1e-3 it equals the min (diff T·log n).
- Zero-weight groups are excluded exactly. A NaN from 0·inf was found and fixed before commit.
- The R29 trade-off case: candidate A scores +0.5 on four groups and −1.5 on hidim; candidate B scores 0 everywhere.
  - The mean picks A: 0.10 vs 0.
  - Softmin picks B at every T tested: A scores −0.73 / −0.32 / −0.09 at T = 0.5 / 1 / 2.

**Regression checks.**
- Defaults: CMA sha f7e45a77; `tiny_wave` defaults d88a3b87 and P1b combo dd39b24e, both unchanged.
- combo + softmin (T = 1) gives c6925de2; combo + min gives a90a73a6. Both finite and both select differently.
- `group_agg` without `term_norm` raises.

**Not yet measured.** Whether it protects hidim and held-out transfer. The next experiment is the R29 harness at σ = 0.15 comparing uniform, adversarial, softmin (T ∈ {0.5, 1}) and min. Score it on the hidim Δ and the held-out s24a6 Δ.

**Speed.** 1.0x; host-side numpy.

## 29. M1 review fixes (independent 2-lens review of 4eab2dc)
**Findings.** The review raised 1 major and 6 minor issues; the default path was confirmed exact. All are addressed; details are in `reports/prototypes/M1/REVIEW.md`. The fixes:
- `guard_every` resume: documented, with a runtime warning.
- The val pair no longer overwrites reliabilities.
- `adv_ref` is only kept under `adv_scale_invariant`.
- `term_norm` is validated, and `"none"` is now a no-op.
- round11 applies FIDELITY keys as overrides.
- eval_hook exposes the per-scenario program again.

**Checks.**
- Defaults:
  - CMA sha f7e45a77;
  - `tiny_wave` defaults d88a3b87 and combo dd39b24e, unchanged;
  - `perf_gate --quality-only` PASS;
  - the default `cma_state` no longer carries `adv_ref`.
- `term_reliability` + `batch_val_evals`: the saved `last_rel` is finite for groups (NaN for catch, as designed).
- `term_norm="none"`: hist identical to defaults. `term_norm="Z"`: AssertionError at start.
- `guard_every=3, iters=3, save_cma_state`: the warning is printed.
- round11 smoke with FIDELITY `seed`/`time_limit` overrides, tiny sizes, output to scratch: DONE, and the real checkpoint was not touched.

## 30. `sigma0` kwarg for groups CMA (D7 enabler); default exact
**What changed.**
- `cma_refine_groups(sigma0=0.08)` replaces the hard-coded initial step size.
- S4-0's diag `sigma_null` now uses `sigma0`; it previously assumed 0.08, a caveat in §23.
- R29 recommends σ0 = 0.15 paired with a hidim-protecting `group_agg` or gate. Before this change, production code could not set it.

**Checks.**
- Default: CMA sha f7e45a77.
- `sigma0=0.15` with `tiny_wave`: finite, sha 35572e00.

**Speed.** 1.0x.

## 31. R32 result: `group_agg` vs adversarial weighting (quality, not speed)
**Setup.** Production `cma_refine_groups` at `sigma0=0.15`, M1 objective flags, no catch, 15 gens, 3 seeds. Truth: K150 / B24, 16 units per group.
- **Adversarial (A) is best.**
  - hidim: +5.5% vs uniform's +15.9%; A−U −10.4 pp [−17.7, −4.4].
  - Held-out s24a6: −4.8%; A−U −4.1 pp [−8.3, −1.2].
- **softmin τ1:** about half of A's effect.
- **min and softmin τ0.5:** indistinguishable from uniform.

**Mechanism.** It is proxy noise on hidim, not outvoting. Details are in `reports/prototypes/summaries/R32_summary.md`.

**Consequence.**
- `group_agg` (§28) stays opt-in and unused by default.
- Recommended discovery setting: `sigma0=0.15`, `adversarial=True`, `group_agg=None`.

## 32. R31: CE planning on the 17-env deployment benchmark; `ND_CE_ALPHA` default → 3.0
**Setup.** `suite.run_bench_seeds`, exact path, all 17 `final_bench` envs, 16 paired seeds. z is the paired difference divided by the pooled seed SD, winsorised at ±3, with a bootstrap CI over envs.

| Artifact | α | mean z [95% CI] | improved / worse / tied |
|---|---|---|---|
| v2 (final_bench default) | 3 | **+0.60 [+0.37, +0.85]** | **14 / 0 / 3** (9 envs with CI > 0, none below) |
| v2 | 1 | +0.22 [+0.06, +0.40] | 9 / 5 / 3 |
| v11exp | 3 | +0.47 [+0.17, +0.77] | 11 / 4 / 2 (1 below 0: DiscountingChain, −1e-4 abs) |
| v11exp | 1 | +0.57 [+0.35, +0.80] | 14 / 1 / 2 |
| v11exp | 0.3 | +0.22 [+0.06, +0.41] | 11 / 4 / 2 |

`ND_CE_ALPHA=0` is bitwise identical to flag off on 3 envs × 16 seeds.

**Where the gains are.**
- MinAtar pixel envs: Asterix, Freeway, SpaceInvaders, Seaquest (v2).
- DeepSea, UmbrellaChain, MemoryChain (v2), MNISTBandit, FourRooms.
- No gain on CartPole, MountainCar or Acrobot: every arm sits at the return ceiling or floor.

**Diagnostics.**
- All 64 slots saturate on pixel envs and on Catch, yet gains persist.
- `ND_CE_SLOTS=256` turns Catch from null to +0.95 z (CI > 0), at about 2× wall time.
- One failure mode: "junk slots" on near-constant descriptors (DiscountingChain, SimpleBandit: about 2 effective of 64 slots). Harmless in magnitude.

**Cost.** CE adds +2–25% CPU wall time.

**Change in this commit.**
- `ND_CE_ALPHA` now defaults to 3.0. This only matters with `ND_CE_PLAN=1`; flag-off CMA sha is still f7e45a77.
- It is also the initial value of the trainable `ce_alpha` in discovery.

**Caveats.**
- Absolute effects are small in per-step normalised reward.
- No multiple-comparison correction: 34 cells per arm. The sign counts are the robust evidence.

**Production.** Turning `ND_CE_PLAN=1` on in final_bench or deploy is the owner's decision. Evidence for it: a deployment-level gain on two artifacts with no retraining.

## 33. R33: discovery with CE planning on; `apply_artifact_arch` auto-enables CE for CE-trained artifacts
**Setup.**
- Production `cma_refine_groups` at c3acb1e with the R32 recipe: σ0 0.15, adversarial, M1 flags, no catch.
- Search: B8, K50, 3 scenarios, pop 16, 15 gens, 3 seeds, start rule v11exp.
- Arms: OFF is `ND_CE_PLAN=0`. ON is `ND_CE_PLAN=1`, α0 1, with `ce_alpha` added to train_keys.
- Truth: K150 / B24, 7 groups × 16 units, scored once with CE off and once with CE on, all CRN-paired.
- Full tables are in `reports/prototypes/summaries/R33_summary.md`.

| Comparison (Δ pp of start regret, whole-curve, all-7) | Δ [hier 95% CI] |
|---|---|
| ON rule with CE − OFF rule without CE (the main question) | **−14.3 [−17.0, −11.3]**. Every group and every seed is negative; late-25 is −28.6 |
| OFF rule + CE bolted on − OFF rule | −13.1 [−15.5, −10.5] |
| ON with CE − OFF + CE (co-adaptation) | −1.2 [−2.9, +1.0]. Late-25 is −4.4 [−8.0, +0.1]; only chainlike is significant (−2.8) |
| ON rule deployed **without** CE − OFF rule | **+3.6 [+2.1, +5.3]**: a CE-trained rule depends on CE |
| Start rule + CE − start rule (no discovery) | −13.1% [−15.2, −10.5]. Every group's CI is < 0 |

**Findings.**
- About 90% of the gain is the CE planner itself.
- Co-adapting the rule during discovery adds a small amount, which is not yet significant.
- Trained `ce_alpha` random-walks around 1 (finals 1.15 / 0.61 / 1.20) with no common direction. Do not train it in its raw parametrisation; it stays opt-in (`SCALAR_DEFAULTS`, train_keys only).
- CE does **not** fix the hidim / hidimlong discovery regression: +12.7% / +18.6% against the matched start+CE baseline.
- Cost: ×1.24 CMA s/gen; truth K150 ×1.19.
- Caveat: R33 rebuilt the R32 harness, which was ephemeral. Its absolute regrets are not comparable to R32's; every comparison here is internally paired.

**Change in this commit (R33 recommendation 2, the §25 open item).**
- `rule_episodic.apply_artifact_arch` now switches CE on for an artifact that was discovered with it.
  - Detection: a `ce_alpha` leaf in the rule, or `meta.flags.module.CE_PLAN is True` (S3-2 lineage meta).
  - It also restores the recorded `CE_SLOTS`, `CE_THETA`, `CE_H`, `CE_SWEEPS` and `CE_ALPHA`.
- The next `apply_artifact_arch` call undoes all of this, in the same way as `CONTRAST_DIR` / `ND_DIRSCALE` (bug-6 semantics).
- `ND_CE_AUTO=0` opts out, for example for R33's "deployed without CE" ablation.
- None of the 19 artifacts in `artifacts/` has a `ce_alpha` leaf or CE meta, so every existing deployment is unchanged.
- `bench/check_ce_auto.py` covers the cases: v2 and v11exp untouched; leaf → on → reset; meta constants restored and reset; meta with CE_PLAN False; opt-out; a caller-set CE_PLAN preserved. 12/12 PASS.

**Review fixes (two independent reviewers of e4b9a81; all findings addressed in the next commit).**

| Finding | Fix |
|---|---|
| `package()` drops `meta`, so a CE-discovered rule with fixed α (no `ce_alpha` leaf) lost its marker and deployed without CE | The record now lives **in the rule**: static scalars `_ce_plan`, `_ce_slots`, `_ce_theta`, `_ce_h`, `_ce_sweeps`, `_ce_alpha0`, written by `cma_refine_groups` through `rule_episodic.ce_rule_static`. Packaging keeps them (checked) |
| `meta.flags.module.CE_PLAN` reflects the process env, not whether CE memory was built (e.g. `blackbox_cma.cma_refine` never builds it) | The meta path is dropped. Only `cma_refine_groups` (CE memory through `_with_ce`) writes `_ce_plan: True`. `blackbox_cma` marks children of CE parents `_ce_plan: False` |
| A CE-free refinement of a CE parent inherits the `ce_alpha` leaf and would auto-enable | `ce_rule_static(..., active=False)` writes `_ce_plan: False`, which overrides the leaf |
| The restore snapshotted CE constants for every `contrast_dir` / `dirscale` artifact (v6–v11exp), reverting a caller's CE choice between applies. This changed behaviour for existing artifacts | CE is snapshotted and restored only around artifacts that switched it on |
| `suite._arch_flags` (program-cache key) lacked the CE constants, which are read at trace time, so a later CE artifact could reuse an earlier one's compiled program | CE_PLAN / SLOTS / THETA / H / SWEEPS / ALPHA added to the key (in-memory key only) |
| Thread race: `run_bench_seeds` re-applies per worker thread, and the restore-then-set briefly exposes the restored state | Re-applying the artifact already applied (`art is _ARCH_LAST`) is a no-op |
| `check_ce_auto` v11exp contrast check was vacuous | Fixed. The script now covers 22 cases: record writing, packaging, cache key, idempotence, caller A/B preservation |

**Known limitation (not fixed).** The ad-hoc probes `bench/fval_chain.py`, `fval_v4.py`, `fingerprint.py` (`_disc_prod`) and `initfactor_probe.py` build memory with plain `initial_memory` and never call `ce_memconfig`. A CE-trained rule run through them is evaluated **without** CE even when the flag is on. The production paths (`deploy.make_inner_trainer`, `suite`, `nanodisco_pixel_bench`, `cma_refine_groups`) do build CE memory.

## 34. End-to-end wall time: original 1d73ad4 vs HEAD, every workload (CPU)
**Method.**
- Two `git archive` trees: `1d73ad4` and HEAD at measurement start, 1f0e876. The CE-record commits after it do not touch the CE-off compute.
- One process at a time on the shared 4-vCPU box. orig/head interleaved, JAX 0.12.1 CPU, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.1`.
- Every run uses a **fresh HOME**, so the compile cache starts empty ("cold"), unless marked warm.
- Inner-loop tps uses the pre-INT `perf_gate` harness (`git show 8ef2c68:bench/perf_gate.py`) in both trees, because HEAD's gate needs `mdps.Stepper`, which the original lacks.
- Scripts are in the session scratchpad (`e2e/{run_all,run_stage2,run_stage3}.sh`, `wave.py`, `bench.py`).

| Workload | Original | HEAD | Speedup | Notes |
|---|---|---|---|---|
| Inner loop, discrete B64 (median of 3, tps) | 51.3k | 85.1k | **1.66x** | per round 53.9/51.1/51.3k vs 85.1/89.4/78.7k |
| Inner loop, discrete B256 | 50.3k | 83.5k | **1.66x** | |
| Inner loop, continuous B32 | 23.8k | 35.6k | **1.50x** | |
| Inner loop, continuous B128 | 24.6k | 39.8k | **1.62x** | |
| Discovery, steady state (s/gen; = (12-gen − 4-gen) / 8, same HOME) | 20.2 | 11.4 | **1.78x** | groups CMA: B8, 2 scen, pop 8, K50, base16/fewact/hidim + catch, adversarial |
| Discovery, fixed cost per process (compile + setup) | 67 s (cache gives nothing) | 72 s cold / **12 s warm** | 0.93x cold / **5.5x warm** | warm = rerun / resume / sweep with the same shapes on the same machine |
| Discovery, 4-gen run (2 rounds) | cold 129/136 s, warm 139/133 s | cold 99/94 s, warm 48/46 s | **1.37x cold / 2.9x warm** | short runs are dominated by fixed cost |
| → projected 100-gen run | ≈2090 s | ≈1210 s cold / ≈1150 s warm | **≈1.73x / 1.82x** | derived from the two rows above |
| Deploy benchmark (`final_bench`, 6 envs × 2 seeds, K400, artifact v2, cold) | 148.7 s | 67.5 s | **2.20x** | B1 timers + P6 compile-once suite. 12/12 rows, 0 fails |
| ↳ with `ND_CE_PLAN=1` (α 3) | – | 68.5 s | CE costs +1.5% here | CE is active: MemoryChain finals 0.047/0.165 vs 0.007/−0.007 |
| `final_validation.py` v2 (2 rounds, cold) | 132 / 137 s | 73 / 79 s | **1.77x** | deterministic within each tree (r1 == r2) |
| `cont_bptt.py 16 32 8` (2 rounds, cold) | 61 / 60 s | 60 / 61 s | **1.0x** | compile-bound: iter 0 is 37 s in both; meta-gradient path untouched. Results equal to ≈1e-8 |
| `cont_evaluate.py` halfcheetah 60 upd × B256 (2 rounds, cold) | 518 / 552 s | 516 / 501 s | **1.05x** (noise) | physics-bound (Brax/MJX CPU ≈1.3k tps); the rule-side work does not touch it. P5 `chunked` (rounding, not default) was 3.2–3.45x here |

**Quality, the same workloads.** Bit-level differences are expected wherever the work is rounding-class: stochastic inner training amplifies them. Nothing degrades:
- **Discovery hist** tracks over 12 gens: 10 of 12 gens within 1.5e-3, the largest gap 6.0e-3 (gen 12: −0.7934 vs −0.7994; gen 4 is 3.7e-3).
- **`final_validation`** (higher is better):
  - original: k150 det / stoch / noisy 2.73 / 1.27 / 1.42; k300 2.86 / 1.03 / 1.20; Catch max 0.875 / 0.875.
  - HEAD: k150 2.91 / 1.22 / 1.46; k300 2.81 / 1.09 / 1.23; Catch max 1.0 / 1.0.
- **Deploy benchmark** sum of 12 finals: 0.410 vs 0.398; peaks are equal on 10 of 12.
- **cont_evaluate** max reward/step: 0.207 vs 0.211.

**Reading.**
- **Steady state.** The program is ≈1.6–1.8x faster on CPU everywhere the rule/agent inner loop dominates: inner loop, discovery per generation, final_validation. The deploy benchmark reaches 2.2x through compile-once.
- **Fixed cost.** Compile time per process is unchanged cold (≈70 s). The persistent cache cuts it to ≈12 s for reruns, resumes and same-shape sweeps. It does not help a fresh container, nor any shape change.
- **No gain.** Physics-bound continuous evaluation (halfcheetah) and the BPTT meta-gradient script: neither was in the optimisation scope. The opt-in P5 `chunked` solver is the measured lever for physics.
- **GPU unmeasured.** These are CPU numbers. On the T4 the launch-bound regime favours the kernel-count reductions (2.5–3.5x fewer kernels/step); still unmeasured (§6 checklist).
- **Hygiene.** The real `artifacts/contbptt_final.pkl` is unchanged (md5 00758637…); `cont_bptt` wrote to scratch copies.

**§33 addendum: verification of the CE record (3a8e4a4, run after the §34 timing on a quiet box).**
- `check_cma_bitwise` with defaults: sha **f7e45a77**, hist −1.0617 / −1.0527 / −1.0268. This is bitwise unchanged; the default path does not write a record.
- `ND_CE_PLAN=1 ND_CE_ALPHA=1` check_cma_bitwise:
  - The hist is identical to §25: −1.0396 / −1.0580 / −1.0704. The search is unchanged.
  - `rule` and `best_rule` both carry `{_ce_plan: True, _ce_slots: 64, _ce_theta: 0.9, _ce_h: 0, _ce_sweeps: 20, _ce_alpha0: 1.0}`.
  - The leaf sha moves from 9ae9fe07 to 515d55cb only because those record leaves are hashed.
- Deployment equivalence (`suite.run_bench_seeds`, Catch-bsuite, v11exp, 2 seeds, K100, exact path):

| Artifact and flag | Curve hash | `CE_PLAN` after |
|---|---|---|
| v11exp + record, no flag | **046b4b81** | True (auto) |
| plain v11exp, `ND_CE_PLAN=1` | **046b4b81** | True |
| plain v11exp, no flag | e8b861a9 | False |

  So the record reproduces the flag bitwise end to end, and without either CE stays off.
- `bench/check_ce_auto.py`: 22/22 PASS.

## 35. CE planner cost: `ND_CE_FAST`, `ND_CE_WARM`, and where the overhead actually is (CPU)
Goal: CE planning (`ND_CE_PLAN=1`, §32–33) at the same speed as CE off. Commits 52319f5 (FAST/WARM variants) and c3b0c0d (`ND_CE_FAST_LEAD` / `ND_CE_FAST_VI` profiling sub-switches, default 1). All flags default off; the CMA default sha stays **f7e45a77**, and `check_ce_auto` 22/22 PASS.
- **`ND_CE_FAST=1`** (rounding class): leader clustering scored against the window-start centroids with one batched matmul plus a (T,T) gram, and the transition normalisation folded into the backup (`(n @ v) / tot`, no normalised copy of the (B,C,A,C) table).
- **`ND_CE_WARM=1`** (semantic): value iteration starts from the previous update's V (memory leaf `ce_v`) instead of `max_a r_hat`, so `ND_CE_SWEEPS` can be small. Stationary mode only.
- Unchanged default path: the VI scan now carries only the last Q instead of stacking all sweeps; this is bitwise identical (CE-on α1 CMA hist −1.0396 / −1.0580 / −1.0704, as §25).

**Isolated micro (B32, T20, ms per CE call; A = 3 / 5 / 10 actions):** default 2.16 / 5.64 / 7.30; fast 1.84 / 3.68 / 4.61; fast+warm4 1.29 / 2.04 / 3.19; fast+warm2 1.16 / 1.52 / 2.56.

**In the real pipeline the micro gain does not hold.** `suite.run_bench_seeds`, 4 seeds, K150, min of 4 reps, exec s:

| variant | Asterix | SpaceInvaders |
|---|---|---|
| off (best of 2 runs) | 11.62 | 9.02 |
| default (20 sweeps) | 12.63 (+9%) | 10.16 (+13%) |
| 1 sweep | 11.69 | 9.76 |
| fast | 13.89 | 9.96 |
| fast lead only | 13.16 | 10.77 |
| fast VI only | 12.72 | 9.94 |
| warm, 2 sweeps (no fast) | 11.78 | 9.80 |

- The FAST leader clustering is a **regression** on CPU in the pipeline (Asterix 13.2 vs 12.6 s), although it wins in isolation. FAST VI is neutral. FAST stays opt-in; it may still pay on a GPU (fewer, larger kernels) — unmeasured.
- The 20 VI sweeps are most of the CE cost: 1 sweep or warm+2 sweeps is ≈ off on Asterix and +8% on SpaceInvaders (the rest is clustering plus count bookkeeping).

**Deployment A/B** (`final_bench` envs, v2 artifact, K400, 8 paired seeds, 14 envs that run in this container; R31-style z, bootstrap CI over envs):

| variant | final z vs off | final z vs default | curve z vs default | exec vs off |
|---|---|---|---|---|
| default | +0.74 [+0.23, +1.33] | — | — | 1.107 |
| fast | +0.72 | +0.05 [−0.09, +0.18] | +0.08 | 1.165 |
| warm2 | +0.67 | −0.08 [−0.53, +0.24] | −0.04 | 1.086 |
| warm4 | +0.49 | −0.21 [−0.55, +0.07] | −0.10 | 1.084 |
| fast+warm2 | +0.58 | −0.23 [−0.74, +0.16] | −0.05 | 1.089 |
| fast+warm4 | +0.69 | −0.06 [−0.40, +0.19] | −0.02 | 1.073 |

- On the deploy suite warm saves only 2–3 points of the ≈11% CE overhead (one run per variant; single-env exec swings ±10–15%), and all four warm variants trend slightly negative vs default (none significant). **Default stays the deploy recommendation.**

**R30 harness quality** (v11exp α3, K150, 24 scenarios per group; paired vs default over 4 groups): fast final +1.6% [−1.9, +4.9], curve +0.3%; fast+warm2 final −4.3% [−11.8, +3.0], curve **−2.3% [−4.1, −0.6]** (better); fast+warm4 final −5.2%, curve −1.8%. Warm reduces CE's early-curve cost on these synthetic tasks; it does not carry over to the deploy suite above.

**Discovery (groups-CMA wave, `e2e/wave.py`, warm compile cache, s/gen = (6-gen − 2-gen)/4):**

| variant | s/gen | vs off |
|---|---|---|
| off (2 runs) | 10.7 / 10.3 | — |
| default | 13.0 | **+24%** |
| warm, 2 sweeps | 11.2 | **+6%** |

Off hists are bitwise identical between the two off runs.

**Recommendation (owner decision).** For CE *during discovery* (R33 FIX3/R34 style), `ND_CE_WARM=1 ND_CE_SWEEPS=2` removes ≈75% of the per-generation CE cost (+24% → +6%); its quality effect on discovered rules is untested (semantic). For deployment keep the default (20 sweeps, no warm): the speed gain there is ≤3 points and the quality trend is slightly negative. `ND_CE_FAST` is not a CPU speedup.

## 36. Concurrent fitness-term dispatch in groups CMA (`ND_TERM_THREADS`, default on for CPU); bitwise
Finding: on the CPU backend, programs dispatched back to back from one Python thread execute **one at a time** (toy: 4 independent scans 0.126 s serial = 0.126 s async-dispatched, 0.042 s from 4 threads). A warm discovery generation kept only ≈2.9 of 4 cores busy.
- `_eval_terms` now builds one call per term (each MDP group, catch, pixel terms) and, when a pool is active, runs each from its own thread (`blackbox_groups._term_pool`, shared 8-worker pool). Same executables and inputs, gathered in the original order: results are bitwise identical. First use also compiles the term programs concurrently.
- `ND_TERM_THREADS`: `auto` (default) = on for the CPU backend only (on GPU the programs share one stream and the serial order bounds peak memory), `1` = on, `0` = off. Listed in `lineage.NON_SEMANTIC_ENV`.

**Verification.** `check_cma_bitwise`: sha **f7e45a77**, hist −1.0617 / −1.0527 / −1.0268 (unchanged). Opt-in paths (term_reliability, term_norm z, late_mode softmin, per_scenario init, batch_val_evals, group_agg softmin, diag): identical hist and sha (d85b2064) with threads 0 vs 1. Wave hists identical in every run below.

**Timing** (`e2e/wave.py`: 3 groups + catch, pop 8, K50; s/gen = (6-gen − 2-gen)/4; interleaved, warm compile cache):

| ND_TERM_THREADS | run 1 s/gen | run 2 s/gen | cold 2-gen process wall (no cache) |
|---|---|---|---|
| 0 (serial) | 10.2 | 11.8 | 83.5 s |
| 1 (concurrent) | 6.0 | 7.2 | 72.7 s |

≈**1.65x per generation** (11.0 → 6.6 s), on top of §34's 1.78x: discovery is now ≈3x the original 20.2 s/gen at this config. The single-member center/elite evals are not yet concurrent with each other (next).
- **Follow-up: center + elite validation evals dispatched together** (`fitness_by_group_many`, used by the guard block when the term pool is active and `batch_val_evals` is off): all (member, term) single-member programs run concurrently. Bitwise: `check_cma_bitwise` f7e45a77; the opt-in-path check with `batch_val_evals=False` gives identical hist/sha (d85b2064) with threads 0 vs 1. Interleaved A/B vs 5df3acb (3 rounds, s/gen): 5.70 / 5.92 / 7.05 vs 6.38 / 5.60 / 5.65, median 5.92 → 5.65 (≈1.05x, within noise). With both changes the box is saturated: a warm 4-gen span uses ≈3.8 of 4 cores (was ≈2.9), so further overlap (e.g. guard evals of gen g with the population of gen g+1) has little CPU headroom left; on a GPU it remains the LL5 lever.

## 37. Persistent compile cache in the adoption gate (`wave_gate.py`, `validation_server.py`); bitwise
Both gate entry points now call `compilecache.enable_if_unset()` first (`ND_COMPILE_CACHE=0` opts out), like groups CMA (§13). Every gate previously recompiled its grid programs (one per group shape) in each process. CPU check (2 rules, base16, 1 family, K20): grid 15.2–15.7 s cold / no cache → 4.9–5.0 s warm; the cell delta (+0.05367481687911574) is identical with cache cold, warm and off. GPU projection (3x verifier, T4 compile ≈3–4 s/program): ≈1.2–1.4x per gate.
Also fixed a pre-existing crash: `validation_server.seeds_needed` raised `ValueError` (NaN → int) when fewer than 2 finite units exist; it now reports `units: None`.

## 38. Deploy suite: `reset_cond="auto"` resolves to the plain step off CPU; bitwise
`suite.run_bench_seeds(reset_cond="auto")` put the gymnax auto-reset behind `lax.cond(any(done))` for every non-classic-control env, in both the training and eval envs. On CPU that skips the reset math on most steps. On a GPU every conditional is a device→host predicate copy plus a host sync, i.e. one per env step of every rollout (≈8,000 per seed of training at K400×H20, plus eval), estimated at 0.4–0.7 s per env against 2–5 s of T4 execution (3x verifier). "auto" now enables the gated reset only when `jax.default_backend() == "cpu"`; explicit True/False are unchanged.
**Verification (CPU, reset_cond True vs False, 2 seeds, K60):** curve hashes bitwise identical on all 11 discrete envs (5 MinAtar incl. Breakout/Asterix/Freeway/SpaceInvaders, Catch, DeepSea, MemoryChain, UmbrellaChain, DiscountingChain, MNISTBandit, FourRooms). Classic control already used the plain step. CPU behaviour is unchanged. T4 projection 1.1–1.4x on deploy-suite wall (unmeasured; queued for the Devin T4).

## 39. Protocol A deploy bench through the compile-once suite (`bench/protocol_a.py`, engine "suite" default); bitwise
`protocol_a.bench_rule` called the legacy `run_bench` once per (env, seed): a fresh trace + XLA compile for every seed (38 per rule at the default allocation), then a serial in-loop validation scan. It now runs all seeds of an env as one `suite.run_bench_seeds` program in exact mode (seeds via `lax.map`, batched snapshot validation): one compile per (env, artifact).
- The suite's eval stream is now a traced per-seed argument (`eval_seeds`; `None` = legacy fixed key 999), so protocol A's fresh per-seed eval keys (`eval_seed_for(seed)`) go through the same compiled program. Integer key derivation is exact, so a traced seed gives the constant-key bits.
- `engine="legacy"` (or `ND_PROTOA_ENGINE=legacy`, CLI `--engine legacy`) keeps the old loop. A failing env records an error row for each of its seeds (still loud, never dropped). Per-seed `wall` is the env program's wall / n seeds.

**Verification (CPU).** v10 artifact, K40, seeds 3000/3001 on Catch and Breakout-MinAtar: per-seed greedy curves identical to `run_bench` for fresh and legacy eval keys (8/8), and `bench_rule` final/peak identical between engines (4/4). K400 timing run below: all 12 finals identical.

**Timing** (v10, K400, 4 seeds each on Asterix-MinAtar, Catch-bsuite, DeepSea-bsuite, cold processes): legacy **312.7 s** → suite **95.8 s** = **3.26x**. On the T4 the legacy path also paid one serial in-loop greedy-eval `lax.cond` per validation (host sync), which the snapshot path removes, so the GPU ratio should be at least this (queued for the Devin T4).

## 40. final_validation: K150 read off the K300 run, kinds in one program, jitted Catch (`ND_FVAL_FUSE`, default 2); bitwise
`bench/final_validation.py` ran 6 inner-training programs (K150 and K300 × det/stoch/noisy, 3 seeds vmapped each) plus 2 eager Catch runs.
- **K150 from K300.** `scan_online_inner_updates_adam_curve_vec(extra_validation=(149,))` also validates at update 149. Training never depends on the scan length and `jax.random.split(key, (K, H))` is prefix-stable (threefry partitionable, checked), so that row *is* the K150 run's final score. `eval_discovered_many` / `_eval_discovered_program` pass the new static `extra_validation` through (default `()`: programs unchanged).
- **Kinds in one program.** `evaluate.eval_discovered_grouped`: groups of runs in one jitted program, groups one after another (`lax.map`), each group's runs vmapped exactly as `eval_discovered_many` does; `reward_noise` becomes per-run data (det/stoch add `0.0 * noise`, exactly zero). One program instead of three.
- **Catch.** `catch_nano_eval.run_catch_many`: both seeds as one jitted program (`lax.map` over seeds, rule and agent as arguments; cache keyed on the rule-module flags) instead of two eager scans.
- `ND_FVAL_FUSE`: 0 = legacy (6 programs + eager Catch); 1 = K-fusion + jitted Catch (3 programs); **2 = default**, 1 + kinds grouped (1 program); 3 = all 9 runs in one 9-wide vmap (fastest, but float rounding differs from the 3-wide programs and the inner RL amplifies it: k300_det 1.887 → 1.847; **not bitwise**, opt-in only).

**Verification (CPU, v10 artifact, cold processes, no compile cache).** Levels 1 and 2: every k150/k300 mean (full precision) and per-seed value, and both Catch rows, identical to level 0. Direct check at K30/K60: all common validation rows of the short run equal the long run's, and the extra index leaves the long run's final unchanged (3/3 kinds). Jitted Catch at K300: curves identical to `run_catch` (2/2 seeds).

| ND_FVAL_FUSE | programs | wall (s) | vs legacy | bitwise |
|---|---|---|---|---|
| 0 (legacy) | 6 + 2 eager | 76 | 1.00x | — |
| 1 | 3 + 1 | 41 / 48 | 1.6–1.85x | yes |
| 2 (default) | 1 + 1 | 39–44 | 1.7–1.95x | yes |
| 3 | 1 + 1 | 34 | 2.2x | no |

(The 48 s level-1 and 39 s level-2 runs predate the jitted Catch: 9.0 s vs 11.7 s for the 2 Catch seeds.) On the T4, where each program costs a few seconds of compile and every step is launch-bound, going from 8 programs to 2 should be worth more than on CPU (queued for the Devin T4).

**§39 follow-up: envs in flight.** The suite engine now runs envs through `suite.run_suite` (grouped by seed count), `ND_SUITE_WORKERS` (default 2, as in `final_bench`) envs at once: one compiling while another executes, same programs and inputs. Same K400 run (3 envs × 4 seeds, v10): **55.5 s** (serial suite 95.8 s, legacy 312.7 s) = **5.6x vs legacy**, all 12 finals identical and in the same row order. `check_cma_bitwise` after §39–§40: sha f7e45a77 (unchanged).

**§37 follow-up (doc fix).** The T4 checklist (roadmap, P1c summary, `wave_gate --chunk` help) said to run the gate with `--chunk 48`/96 on a GPU. A look evaluates only len(families) × reps = 6 units per group and every launch is padded to exactly `chunk` runs, so 48 pads 8x: T4 row model t(2304 rows) ≈ 96 ms/step vs t(288) ≈ 14.4 ms/step, ≈6.7x slower gate execution. The docs and help text now say to keep the default 6 (a chunk change also changes rounding, so it must stay fixed anyway).

## 41. Agent init as one jitted program (`agent.init_params`, `ND_INIT_JIT`, default on); bitwise
Called eagerly, `init_params` ran ~20 separately compiled eager ops (every `jax.random.normal` shape is its own small XLA compile, ≈0.4 s each; the §34 cold-compile profile counted 21 of them, 7.9 s, in a cold discovery start). The random draws now run as one jitted program per config (`_init_params_jit`, config static). Only the `key_action` / `time_code` normalisations (and the key_mode-1 QR) stay eager: inside a jit XLA fuses the norm reduction differently, giving 1-ulp differences in `key_action`, so they are applied to the jitted draws outside it. Under tracing (a caller vmapping/jitting init) the original op-by-op construction is traced unchanged. `ND_INIT_JIT=0` restores the all-eager path (listed in `lineage.NON_SEMANTIC_ENV`).
**Verification.** 7 configs × 3 seeds (key_mode 1/2/3, key_src obs/torso, key_center 0/1/2/False, list torso): parameter hash identical with `ND_INIT_JIT` 0 and 1 (2c43ecd5…). `check_cma_bitwise` sha f7e45a77; suite vs `run_bench` bitwise on Catch (4/4).
**Timing (cold process, CPU).** First init of the deploy agent config 4.77 s → 2.39 s; 7-config × 3-seed loop 22.9 s → 14.4 s. A fixed per-process saving of a few seconds per new config, i.e. for short tools (gates, protocol A at ≈55 s, final_validation at ≈40 s) and cold T4 starts; nothing per generation.

## 42. Review of §35–§41 (3 reviewers + adversarial verifiers)
No correctness bug in the changed numerics: every finding was a nit, an error-path change or a latent hazard. Fixed anyway:
- Protocol A suite engine: a bad artifact (missing/corrupt pickle) gives error rows for every (env, seed) again, as the legacy engine did, instead of an exception; unavailable gymnax envs get the same attributable message as `pixelenvs.make_env`; `paired_table` warns when rules were benched in different `ND_SUITE_FAST` modes, and `protocol_a_run --reuse` no longer reuses a result from the other mode.
- `final_validation`: `ND_FVAL_FUSE` must be 0–3 and is recorded in the JSON (`fval_fuse`; level 3 is not bitwise).
- Term threads (§36): JAX's config context managers are thread-local, so a caller inside e.g. `with jax.default_matmul_precision(...)` would have had its term programs traced under the global value in pool threads. The caller's effective values are now re-entered in the worker where they differ (no change in the normal case: `check_cma_bitwise` sha f7e45a77). No in-repo caller uses such a context.
- `bench/gpu_width.py`: the `*_ratio_vs_first` columns of `batch_val_evals=1` rows were normalised to the bve=0 baseline; now per bve (raw `s_per_gen` was always right). `bench/suite_ab.py`: final = mean of the last ≤4 finite points (was /4), None-safe diff.

## 43. R35 CE descriptor landed opt-in (`ND_CE_DESC=key|exact|oracle`, `ND_CE_DIAG`); defaults bitwise
R35's recommended patch (`reports/prototypes/R35/R35_recommended.diff`, written against 5906f22) is ported by hand onto the CE FAST/WARM code: `exact` = exact-match leader assignment on the agent's frozen key pre-activation `key_obs(obs)` with the phase clock zeroed (32-d, no EMA centring; never merges distinct observations until the lane is full); `oracle` = the same on a fixed Gaussian projection of the raw env observation (upper-bound prototype); `ND_CE_DIAG=1` = host callback of slot ids / obs hashes / blocked opens into `rule_episodic.CE_DIAG_SINK`. `meta_train._rollout_then_grad` passes the raw observations and the key pre-activation to the rule only when one of these is on. The exact/oracle descriptor bypasses the `ND_CE_FAST` leader path (the VI part of FAST/WARM still applies, so `exact` + `ND_CE_WARM=1 ND_CE_SWEEPS=2` + more slots is the R35-suggested capacity experiment). `CE_DESC`/`CE_DIAG` key the suite program cache. Invalid `ND_CE_DESC` raises.
**Verification.** `check_cma_bitwise` sha f7e45a77 (CE off); `check_ce_auto` ALL PASS; `ND_CE_PLAN=1` default descriptor: suite curves on FourRooms (2 seeds, K40) identical to HEAD (1898b8f2). exact / oracle / exact+FAST+WARM2+256 slots run and stay finite (FourRooms, Catch). R35 measured exact-64 +0.03 z vs CE-64 (n.s.) at ×1.085 compute: **not a default**; it is the base for the capacity work (Oracle-256 +0.29 z).

## 44. First T4 measurement: `perf_ab.py --platform cuda` (Tesla T4, jax 0.12.1, driver 580)
This is the first GPU number in this log. It was run by a Devin session on a Tesla T4, with `perf_ab.py --platform cuda --rounds 3 --batches 64,512,2048 --mem-fraction 0.5`. The script's default child cap of 0.1 ran out of memory at B2048. It compares the original baseline commit with the branch head as fetched at about 22:16 UTC (job 1) and takes the median of 3 rounds. The baseline needed a temporary `mdps.Stepper` compatibility shim; Devin removed it after the run.

| batch | discrete tps base → cur | speedup | continuous tps base → cur | speedup |
|---|---|---|---|---|
| B64 (cont B32) | 128,202 → 312,280 | **2.44x** | 56,799 → 94,805 | **1.67x** |
| B512 (cont B256) | 378,579 → 820,434 | **2.17x** | 189,321 → 309,909 | **1.64x** |
| B2048 (cont B1024) | 369,355 → 982,365 | **2.66x** | 236,110 → 337,493 | **1.43x** |

quality=ok at every batch. Step wall time was 523 s.

**What this tells us.**
- Discrete gains on the T4 (2.2–2.7x) are about twice the CPU gate's figure (1.23x). That is the launch-bound effect the kernel-count reductions (§3–§12) predicted.
- The baseline saturates at about 375k tps from B512 up. The current code is still climbing at B2048 (982k), so on the GPU the old per-step program was bound by kernel launches, not by FLOPs.
- Continuous gains are smaller (1.4–1.7x). Brax-side physics dominates there and was out of scope.

## 45. T4 results for the deploy and eval tooling (§39–§40), plus free width at the discovery shape
These were run by Devin on the same Tesla T4. Job 1 used head 04a2d03 and job 2 used a head at b584da6 or later. Every run used `XLA_PYTHON_CLIENT_MEM_FRACTION=0.6`, and every process started cold.

| what | before | after | speedup | bitwise |
|---|---|---|---|---|
| Protocol A, v10, K400, Asterix+Catch+DeepSea × 4 seeds (`--engine legacy` vs `suite`) | 197 s | 48 s | **4.10x** | all 12 finals/peaks identical |
| final_validation v10 (`ND_FVAL_FUSE` 0 → 1 → 2) | 49 s | 28 s → **18 s** | **2.72x** | all lines identical |
| final_validation level 3 (9-wide vmap, opt-in, not bitwise) | — | 18 s | no gain over level 2 | k300 det 1.94 → 1.90 |

Per-seed Asterix fell from 25–31 s (legacy) to 10 s (suite). On the T4 the CPU-measured ratios hold or improve (CPU: 3.26x without envs in flight, 2.1x for fval). Level 2 stays the default; level 3 buys nothing on the T4.

**Suite exact vs fast** (`suite_ab.py`, Breakout+Asterix+Catch+CartPole, 8 seeds, K400, 2 rounds):
- Warm wall: exact **47.7 s** vs fast **17.4 s** = **2.74x**.
- Warm Asterix exec: 25.6 s vs 7.6 s = 3.4x.
- Cold: 104.2 s vs 72.4 s.
- max|final exact − fast| = 0.053; curve hashes are stable within each mode across rounds.

The `lax.map`-over-seeds exact mode is the deploy suite's biggest remaining GPU cost. Switching the default to fast changes eval bits, so it stays an owner decision (`ND_SUITE_FAST=1`).

**Free width at the discovery shape** (`gpu_width.py`: scen 6, batch 24, K150, 1024 slots, 3 groups + Catch):

| pop | lanes/term | s/gen | cost ratio | pop ratio |
|---|---|---|---|---|
| 8 | 1152 | 19.98 | 1.00 | 1 |
| 24 | 3456 | 51.24 | 2.57 | 3 |
| 64 | 9216 | OOM: one 11.05 GiB allocation in `jit_popfitness` at a 0.6 cap | — | — |

Command buffers (CUDA graphs, `--xla_gpu_enable_command_buffer=+FUSION,+CUBLAS,+CUSTOM_CALL,+WHILE,+CONDITIONAL`) at pop 8 gave 20.65 s/gen, no gain.

**What this means.**
- At production discovery shape the T4 is **not** launch-bound. Cost per candidate falls only 14% from pop 8 to pop 24, so the device is already nearly saturated at pop 8–24. Larger populations are not free.
- CUDA graphs do not help, because launch overhead is not the limiter here.
- Further discovery gains must cut per-candidate work: FLOPs and bytes in the inner loop, mainly 1024-slot retrieval × B24 × scen 6.
- Memory is the cap on width: about 1.2 MB per lane in a single buffer.
- The `gpu_profile` kernel breakdown (pop 8/64) is queued to say which kernels dominate.

## 46. Native half-precision retrieval GEMMs (`ND_RETR_NATIVE=1`, opt-in, GPU-only)
With `ND_RETR_DTYPE=fp16|bf16`, the N1 flags (§21) only *emulate* half-precision retrieval: inputs are rounded with `reduce_precision` and the GEMM stays fp32, so nothing gets faster. `ND_RETR_NATIVE=1` turns that path into a real fp16 GEMM: `einsum(a.astype(f16), b.astype(f16), preferred_element_type=f32)`. On the T4 this runs on tensor cores (65 vs 8 TFLOPS).

The value semantics match the emulation: half×half products are exact in fp32 and accumulation stays fp32. The only change is the accumulation order inside the GEMM. `ND_RETR_ACC=half` keeps the emulation path.

**CPU checks.**
- Default path: code unchanged (Python-constant branch).
- (4,80,64)×(4,1024,64) similarity GEMM, native vs emulated: max |Δ| 1.7e-4 on values up to 41.5, so relative ≈4e-6. Gradients are finite.
- `check_cma_bitwise` with fp16 + native: finite. hist [−1.0499, −1.0446, −1.0695], vs emulated [−1.0499, −1.0492, −1.0543]. Generation 0 is identical; selection drift starts at generation 1 (accumulation order).
- CPU wall: 28.9 s native vs 9.0 s emulated. Half GEMMs on CPU are slow, so this switch is for GPUs only.

The N1 quality evidence (TOST at ±25% seed SD, 20 cells × 12 seeds) covers this value class.

**T4 A/B:** queued as Devin job 4. It measures `gpu_width` at pop 8/24 and `perf_gate` at B2048 for fp32 vs emulated vs native. Turning it on for discovery is the owner's decision.

## 47. T4 kernel profile of groups-CMA discovery (pop 8, production shape)
Run by Devin with `bench/gpu_profile.py --pop 8`: scen 6, B24, K150, 1024 slots, 3 groups + Catch, a traced 2-generation run.
- **Device busy time is 39.6 s for 2 generations (≈20 s/gen).** That matches `gpu_width` (§45), so the device is busy for the whole generation. The 40% of the span that is idle is setup.
- Mean kernel time is 25 µs, so the run is not launch-bound.

| category | share of busy time |
|---|---|
| GEMM | **55.1%** (all `volta_sgemm_*`/`magma_sgemmEx`, i.e. fp32 SIMT with no tensor cores) |
| fusions | 43.8% |
| scatter | 0.8% |
| copy | 0.3% |

Top kernels:

| kernel | share | count | mean time |
|---|---|---|---|
| `volta_sgemm_64x64_nn` | 21.0% | 38.7k | 214 µs |
| `volta_sgemm_128x32_tn` | 13.1% | 5.1k | 1.01 ms |
| `input_exponential_reduce_fusion_1` | 11.9% | 1.8k | 2.61 ms |
| `volta_sgemm_64x32_sliced1x4_nn` | 8.5% | — | — |
| `input_reduce_fusion_56` | 5.5% | — | — |
| `volta_sgemm_128x64_nn` | 3.4% | — | — |
| `input_exponential_reduce_fusion` | 3.3% | — | — |

The softmax exp/reduce fusion over the (Q, 1024-slot) scores accounts for 12% of busy time on its own.

**What this means.** The discovery bottleneck on the T4 is fp32 SIMT GEMMs plus the softmax passes over the 1024-slot score matrix, which are the retrieval. The T4's fp16 tensor cores (65 TFLOPS vs 8 TFLOPS fp32) sit idle. `ND_RETR_NATIVE` (§46) targets exactly this; the A/B is Devin job 4.

The upper bound if the retrieval GEMMs speed up 4–8x is roughly 1.6–1.9x per generation, assuming about 45% of the 55% GEMM share is retrieval. If the native cast also stores the exp output in fp16 (XLA fuses the convert into the exp producer), some of the softmax traffic halves as well.

**Tooling fix.** On the T4, `jax.profiler` segfaulted twice (exit 139 in `execute_sharded`) with XLA command buffers on. `gpu_profile.py` now adds `--xla_gpu_enable_command_buffer=` unless `XLA_FLAGS` already sets it.

Pop 64 again ran out of memory at its 11.05 GiB temp arena. On CPU, pop 2 with 1 group has a 391 MiB arena: 2×90 MiB of (80, 1024) score/exp buffers per lane, plus 4–5 copies of the (1024, 64) slot tables.

## 48. Native half-precision slot tables (`ND_SLOT_NATIVE=1`, opt-in, GPU-only)
With `ND_SLOT_DTYPE=fp16|bf16`, `ND_SLOT_NATIVE=1` makes `initial_memory` allocate `slot_key`/`slot_val` in that dtype. It no longer rounds them into fp32 containers. This halves the bytes the retrieval GEMMs read from the 1024-slot tables, which are the largest buffers in the discovery program (§47).

`slot_mass` stays fp32. Writes round through the `.astype(slot dtype)` that was already there, and reads upcast.

**Not the same values as the emulation, by design.** `lax.reduce_precision(5, 10)` flushes fp16 subnormals to zero. For example 1e-6 → 0 and 3e-5 → 0, whereas `.astype(f16)` gives 1.01e-6 and 2.998e-5. Under the emulation, decayed slot masses below 6.1e-5 became exactly 0, which moves `log(mass + 1e-6)`.

So the native path keeps subnormals, and keeps mass in fp32 (it is 1/128 of the table bytes). Both choices are closer to fp32 than the emulation. The same subnormal point applies to `ND_RETR_NATIVE` (§46): exp weights below 6.1e-5 survive natively.

**Checks (CPU).**
- Defaults: `check_cma_bitwise` sha f7e45a77, unchanged.
- fp16 + native slots: finite; hist [−1.0438, −1.0826, −0.9543]. For comparison, fp32 gives [−1.0617, −1.0527, −1.0268] and emulated slots give [−1.0499, −1.0333, −1.0158]. At this toy shape (64 slots, K10) all three are within selection noise.
- The CPU temp arena grows (391 → 459 MiB at pop 2) because CPU XLA upcasts fp16 operands to fp32 before its GEMMs. Footprint and speed have to be judged on the GPU.

**Inner-loop quality, CPU:** `perf_gate --quality-only` with all four flags on (`ND_RETR_DTYPE=fp16 ND_RETR_NATIVE=1 ND_SLOT_DTYPE=fp16 ND_SLOT_NATIVE=1`) gives PASS quality=ok. The curve fingerprints stay within the gate tolerance (rel 5e-3, abs 1e-3).

**Still to do:** a discovery-level quality A/B before this is used for discovery. The N1 TOST covered the emulation, not this value class. Plus the T4 A/B (Devin job 4b).

## 49. Persistent compile cache in `perf_gate` (and therefore `perf_ab`) and in the `t4_confirm` workers; bitwise
Found by the eval-tooling sweep (workflow wf_c57217ff-556). Every `perf_gate` process re-traced and re-compiled its programs, and `perf_ab` runs it as rounds × batches × 2 trees child processes. `t4_confirm`'s flag workers each recompiled the same flag-off "A" program.

Both entry points now enable the persistent cache unless `ND_COMPILE_CACHE=0` is set or a cache dir is already configured. In `perf_gate` the setup is inline, because `perf_ab` copies the harness into the 1d73ad4 baseline tree, which has no `enable_if_unset`. tps is measured after warm-up, so only the informational compile-inclusive wall changes. XLA_FLAGS are part of the cache key, so flag A/Bs stay separate.

**Measured (CPU, `--quick --only discrete`, B64).**

| run | wall |
|---|---|
| no cache | 7.4 s |
| first cached run | 6.4 s |
| warm | **1.9 s** (3.8x) |

Quality fingerprints are identical across all three. `t4_confirm baseline --quick` on CPU: PASS.

The sweep estimates perf_ab on CPU at about 2x (6 children) and on the T4 at 1.4–1.6x, where 12 of 18 children become warm.

## 50. `fval_v4.py` (the post-wave held-out validation every `*_chain.sh` runs) as 3 mapped programs; bitwise
Found by the eval-tooling sweep. The old script did a lot of separate work:
- 18 unbatched `eval_discovered` calls for the std cells, where each K150 run is a prefix of its K300 run;
- 9 hidim calls;
- 2 eager `run_catch` scans that re-trace per seed;
- every program dispatched serially.

`ND_FVALV4_FUSE=1` (the new default; `0` = legacy) uses three programs instead:
- **std:** one program, `evaluate.eval_discovered_mapped`, which is `lax.map` over the unbatched `_eval_discovered_program` with per-run agents and `reward_noise` as data. It covers all 9 (kind, seed) runs at K300 with `extra_validation=(149,)`; K150 is read from row 149.
- **hidim:** the same program over its 9 runs at K150. It falls back to one program per static set if the families' static fields differ.
- **Catch:** `run_catch_many` (§40).

On CPU the three run from threads (`ND_FVALV4_WORKERS`, default 3; 1 on GPU).

**Verification (CPU, v10, 1024 slots).** Every printed line is identical, and so is every JSON field (the means are full-precision floats over 3 seeds) across std K150/K300, hidim and Catch. The sweep's verifier had already checked the per-run curves with `np.array_equal`, 9/9 runs: row 149 equals the K150 final.

| | cold-ish | warm cache |
|---|---|---|
| legacy | 75.5 s | 75.0 s |
| fused | 52.1 s | **44.6 s** |
| speedup | 1.45x | **1.68x** |

T4 estimate: about 1.5–2x. Update-steps drop by a third, there are 3 programs instead of about 11, and Catch is jitted. §45 measured 2.7x on the T4 for the analogous `final_validation` change.

## 51. Adoption gate grid: (group, chunk) launches dispatched from threads (`validation_server.run_grid`, `ND_GATE_WORKERS`); bitwise
`run_grid` ran its per-group programs, which have different shapes, one after another from one thread. On CPU that runs one program at a time, so one group's compile never overlapped another's execution.

Every launch is now built up front. Unit construction is host-side, cached and seeded, so build order does not matter. Launches are dispatched from `ND_GATE_WORKERS` threads (default 4 on CPU, 1 on GPU) and results are scattered back by unit index. Executables and the fixed chunk width are unchanged.

**Check (CPU, no compile cache, v10 vs v10×1.01, 3 audit groups × 6 families, K40).**
- final/late/auc grids [2, 18, 1] are identical (`array_equal`).
- Wall 42.1 s → 35.8 s (1.18x).
- The sweep measured 1.40x cold and 1.29x warm at K150 with 3 groups.

T4: about 1.0–1.2x (compile overlap only), so the default stays serial there. `wave_gate` calls `run_grid` once per look, and it is on the critical path between waves.

## 52. `cont_evaluate.evaluate`: AOT compile plus ONE execution instead of two; bitwise
The continuous harness ran the whole inner-training scan twice with identical inputs. The first call was compile plus run; the second existed only to time execution. It now does `jrun.lower(*args).compile()`, which is timed as `compile_time`, and then runs the executable once, timed as `wall_time`. With `NANODISCO_COMPILE_ONCE=1` the compiled executable is cached by argument shapes, which keeps the in-process reuse `_RUNNERS` gave. `ND_CONTEVAL_WARM=1` restores the old double run.

**Check (CPU, halfcheetah, 8 updates × B64, no compile cache).** Curves and losses are identical (`array_equal`) for both compile-once modes.

| | total | compile | execution | executions |
|---|---|---|---|---|
| before | 42.1 s | 14.2 s (includes 1 execution) | 4.6 s | 2 |
| after | 35.5 s | 9.1 s | 4.6 s | 1 |

At the §34 config (60 updates × B256, 516 s), execution is about 240 s per pass, so the expected total is about 280 s, roughly **1.85x**. The continuous track is on Hold in the roadmap, so this matters when it resumes.

## 53. `bench/wave_pixel_probe.py`: the post-wave pixel/bsuite probe through the compile-once suite; bitwise (adopting it in the templates is the owner's call)
Every `*_chain.sh` template (v11, round11, …: the next round's chain is `sed` from the previous one) inlines a heredoc that loops `nanodisco_pixel_bench.run_bench` over 5 envs × 1–2 seeds at K400. Each call re-traces and compiles an eager scan with in-loop greedy-eval conds, and the envs run serially. Protocol A had this same pattern before §39.

`wave_pixel_probe.py ARTIFACT OUT_JSON [--inner 400] [--key-ema 1] [--iter-reads 1] [--envs ...]` runs the same probe through `suite.run_suite` in exact mode: seeds via `lax.map`, snapshot validation, legacy eval key 999, and `ND_SUITE_WORKERS` envs in flight. It prints the same lines and writes the same JSON (`{env}_{seed}: {final, peak}`).

**Check (CPU, v11exp, K150, Freeway×2 + Breakout×2 + MemoryChain×1).**
- JSON identical, as exact floats.
- Result lines identical.
- Wall 50 s → **29 s (1.72x)**.
- The sweep measured the full 7-run K400 probe at 139.3 → 54.2 s cold (2.57x) and 83.4 → 35.2 s warm (2.37x), with all 7 curves identical. T4 estimate 2–4x (protocol A measured 4.1x there).

**To adopt:** in the next round's chain template, replace the probe heredoc with
`$PY bench/wave_pixel_probe.py $ART bench/pixel_<round>_probe.json`. The existing templates are untouched.

Note: `bench/pixel_probe.py` and `bench/chain_probe.py` are unrelated older tools. I briefly overwrote them while choosing a filename and restored both from git before committing.

## 54. final_validation: the jitted Catch program overlaps the MDP program on CPU (`ND_FVAL_OVERLAP`); bitwise
With fuse ≥ 1, `run_catch_many` now starts in a thread before the MDP block. It defaults on for CPU and off for GPU, which runs one stream.

Check (CPU, v10): every k150/k300/catch JSON entry is identical. Wall 33/32 s → 31/30 s (about 1.07x; the sweep measured 1.13x). This is small; it was done because it was cheap.

## 55. T4: half-precision retrieval/slot flags at the discovery shape (Devin job 4, step 9)
`bench/gpu_width.py --bve 0` on the production discovery shape (scen 6 × batch 24, inner 150, slots 1024, groups base16+fewact+hidim, Catch on), Tesla T4, s/gen:

| flags | pop 8 | pop 24 | pop 48 |
|---|---|---|---|
| fp32 (default) | 20.11 | 51.04 | (pop 64 OOM, §45) |
| `ND_RETR_DTYPE=fp16 ND_RETR_NATIVE=1` | 19.42 (1.04x) | 48.68 (1.05x) | – |
| + `ND_SLOT_DTYPE=fp16 ND_SLOT_NATIVE=1` | 21.96 (0.92x) | 53.63 (0.95x) | 100.15, fits |

- **Native fp16 GEMMs alone are worth only about 4–5%.** The retrieval GEMMs are not FLOP-bound on the T4. They are bandwidth-bound on the (B,Q,M) score tensor that XLA writes and reads 3–4 times per read (§47: the 128x32_tn similarity GEMM is about 1 ms per call, and the exponential-reduce fusion runs at about 144 GB/s).
- **Native half slot tables were a net loss here.** Half tables are not fp32, so they failed the `shared_qk` precondition. The read then fell back to the unshared path, which recomputes the full similarity GEMM for the post-write read. Commit dae3495 keeps them on the shared path when the fused kernel (§56) is on.
- Half tables do cut memory: pop 48 runs at cost ratio 4.56 for 6x the population.
- **FLOP attribution** (CPU HLO of `jit_popfitness`, dots weighted by loop trip counts): the two retrieval GEMM families are about 52% of discovery FLOPs (`bqm,bmv` 35%, `bqk,bmk` 17.5%). The agent/rollout dense layers (`...i,io->...o` and their jvp/transposes) are about 35%.

## 56. Fused flash-style retrieval kernels (`ND_RETR_FUSED`): opt-in; T4 measurement pending
**Why.** At the discovery shape the two retrieval GEMM families are about 52% of FLOPs (§55), and they are bandwidth-bound on the (B,Q,M) score tensor. On the T4 at B=1152, Q=80, M=1024, K=V=64, the XLA read costs:

| XLA read | fp32 | fp16 native |
|---|---|---|
| one read (sim + softmax + readout) | 17.2 ms | 13.7 ms |
| shared-QK pair (pre- and post-write reads with novelty, as the rule does each step) | 29.6 ms | 26.0 ms |

A fused kernel keeps the scores on chip. It streams the slot table once per memory instance with an online softmax.

**What was built.** Every flag is opt-in, and the default path is bitwise unchanged (CMA sha f7e45a77 re-verified after each commit).
- `nanodisco/fused_retrieval.py`
  - Pallas kernels:
    - `fused_softmax_read`: a single read over 1 or more value tables.
    - `fused_dual_read`: one pass gives the pre-write read and the post-write online-softmax state over the unwritten slots. The post-write state uses the decayed log-mass and masks the overwritten slots. Optionally it also gives the per-query max similarity over live slots, for novelty.
    - `merge_written`: folds the T written rows into that state afterwards. The written rows depend on the pre-write read, so they cannot join the same pass.
  - `rule_episodic` routes the shared-QK reads through these kernels:
    - `ND_RETR_FUSED=1` uses the single read.
    - `=dual` uses the dual read.
    - `=interpret` and `=interpret_dual` run the same kernels on any backend, for testing.
  - Half slot tables keep the shared-QK path when the fused read is on.
- **Pallas on the T4 is refused.** XLA reports: "Triton support is only enabled for Ampere GPUs (compute capability 8.0) and up". So there are two further backends:
  - `nanodisco/fused_retrieval_triton.py`: the same kernels in the Triton DSL, launched by jax-triton through jaxlib's `triton_kernel_call`, which bypasses XLA's emitter. A `custom_vmap` rule folds the population axes into the instance axis. Triton 3.9 emits no tensor-core MMA below sm80, so this backend uses FMA dots on the T4.
  - `nanodisco/fused_retrieval_cuda.py`: hand-written CUDA with `nvcuda::wmma` fp16 tiles (fp32 accumulation).
    - One block per memory instance and one warp per 16 queries, so Q is padded to 80, not 128.
    - Slots are staged in 32-row chunks in shared memory.
    - It is compiled at first use with NVRTC; the PTX `.version` is lowered to 7.0 for older drivers.
    - It is launched through the same jaxlib custom call.
    - It assembles for sm_75: the dual kernel uses 166 registers and 35.6 KiB of shared memory.
  - `ND_RETR_FUSED_BACKEND=auto` picks wmma for fp16 reads on sm70–79, triton for other reads below sm80, and pallas on sm80+.

**Checks (CPU, interpreter).**
- CMA hist with `interpret` and with `interpret_dual` equals the default to 2e-8. The dual path was confirmed to run (9 dual traces).
- `bench/test_fused_retrieval.py` runs apply_rule for 8 steps covering dead, mixed and live slots, with novelty on and KEY_EMA. Both fused modes match the XLA reads: fp32 to ≤1.2e-6, fp16 to 2.4e-4. The novelty branch is exercised.
- The fp16 fused-dual CMA hist [−1.0499, −0.9748, −0.9771] matches the XLA native-fp16 hist [−1.0499, −1.0446, −1.0695] at gen 0. Later gens differ because fp16 rounding changes elite selection. `perf_gate --quality-only` with all half flags and the fused dual read gives PASS quality=ok.
- The T4 microbenchmark (`bench/t4_fused_probe.py`) and the discovery-shape A/B are queued on Devin (job 6).

**T4 microbenchmark (job 6, Tesla T4, B=1152, Q=80, M=1024, K=V=64, fp16 tables, two runs).** `ref` is the XLA native-fp16 path on the same device.

| kind | XLA ref | wmma BMC=32 | wmma BMC=16 | best speedup |
|---|---|---|---|---|
| single read | 13.6 ms | 3.87 ms | 3.55–3.60 ms | **3.8x** |
| proj28 (two value tables) | 12.25 ms | 4.56 ms | 4.17 ms | **2.9x** |
| dual (pre- and post-write reads plus novelty max) | 29.7 ms | 8.6 ms | 6.2–7.5 ms | **4.0–4.8x** |

- Error against the fp32 reference: reads 5.2e-4 max (fp16-level), inv_z 4e-6 relative, novelty max similarity 4.8e-6.
- So the hand-written tensor-core kernel compiled, launched and matched on the first T4 run.
- BMC=16 was faster in both runs: smaller chunks fit more resident blocks. `ND_RETR_WMMA_BMC` now defaults to 16.
- The Triton backend failed in this run with a TypeError: jax-triton 0.5 renamed `out_shape` to `out_type`. Fixed in the next commit; re-measure pending.

## 57. T4 jobs 6–7: fused-backend shoot-out, the split-precision bug, and the half flags at the gate shape
**Probe at B=1152, Q=80, M=1024, K=V=64 (job 7, head 14e6ba3).** Each speedup is against XLA at the same precision on the same T4.

| backend / cfg | single | proj28 | dual (incl. novelty max) |
|---|---|---|---|
| triton fp32 (best of 3 tcfgs) | 22.3 ms, 0.77x | 20.5 ms, 0.79x | 39.1 ms, 0.84x |
| triton fp16 (best of 3) | 35.1 ms, 0.39x | 21.7 ms, 0.56x | 71.0 ms, 0.42x |
| **wmma fp16, BMC16, prefetch off** | 3.67 ms, 3.7x | 4.32 ms, 2.8x | **5.77 ms, 5.15x** |
| **wmma fp16, BMC16, prefetch on** | **2.97 ms, 4.6x** | 3.86 ms, 3.2x | 7.63 ms, 3.9x |
| wmma fp16, BMC32, prefetch on | **2.86 ms, 4.8x** | 3.71 ms, 3.3x | 8.02 ms, 3.7x |
| wmma fp32 split, BMC16, prefetch on | 4.80 ms, 3.6x | 5.22 ms, 3.1x | 10.2 ms, 3.2x |

- **Triton loses everywhere on sm75.** It emits FMA dots here: no MMA below sm80. On sm80+ it would get tensor cores. On the T4 the hand-written tensor-core kernels are the path.
- **Prefetch helps the single read and hurts the dual one.** The dual kernel's two accumulator sets plus the prefetch registers cost a resident block. The default is now per kind: on for single, off for dual (commit aadbab8).
- **The fp32 split mode showed fp16-level error.** The read error was 2.9e-3, against about 4e-6 expected.
  - Cause: XLA's GPU `SimplifyFPConversions` folds `q - f32(f16(q))` to 0 under excess precision, so the Q lo half was all zeros. The same code on CPU keeps it.
  - Fix (aadbab8): hi is now q with the low 13 mantissa bits cleared through a u32 mask, which is exact in fp16, so there is no convert pair to fold. The K/V/P splits happen inside the kernel and were unaffected. Re-measure queued (job 9).
  - The split timing is unaffected: the lo MMAs ran, just on zeros.
- `perf_gate --quality-only` with all half flags plus the fp16 wmma dual read: **PASS quality=ok** (job 6 step 16).

**The half flags at the `perf_gate` shape (job 4 step 10, re-pasted).** Discrete tps over 3 runs each:
- fp32: 101.4k / 97.7k / 100.0k
- `ND_RETR_NATIVE`: 74.0k / 76.1k / 78.3k, i.e. **−24%**
- all half flags: 46.6k / 51.4k / 47.4k, i.e. **−51%**

The half flags are a regression at the gate's small-batch shape. The job 4 step 11 profile (half flags, XLA path) shows why:
- conversions and transposes dominate: `input_add_reduce_fusion_1` 13.3%, `input_transpose_fusion_2` 8.0%, two reduce fusions 4.7% each, and transposes about 2–3% more;
- the fp16 cutlass/turing GEMMs total about 19%.

So the half flags must not be enabled on their own. Their only use is as storage for the fused kernels; the fused-path e2e numbers are pending (job 7 step 19, job 8 profile).

**The register-resident mma.sync kernel (`ND_RETR_WMMA_IMPL=mma`), T4 job 7 at ace545d.** It was correct on its first run, with errors identical to the wmma kernel's. The probe is the same as above, against XLA at the same precision:

| impl / cfg | single | proj28 | dual |
|---|---|---|---|
| wmma fp16, BMC16, prefetch off | 3.60 ms, 3.8x | 4.25 ms, 2.9x | 5.78 ms, 5.1x |
| **mma fp16, BMC16, prefetch on** | **2.65 ms, 5.2x** | **3.35 ms, 3.7x** | **4.92 ms, 6.0x** |
| mma fp16, BMC32, prefetch on | 2.74 ms, 5.0x | 3.30 ms, 3.7x | 7.40 ms, 4.0x |
| mma fp16, BMC32 / BMC64, prefetch off | 3.14 / 3.49 ms | 3.38 / 3.38 ms | 6.97 / 8.53 ms |
| wmma fp32 split, BMC16, prefetch on | 4.86 ms, 3.3x | 5.27 ms, 2.8x | 10.2 ms, 3.1x |
| **mma fp32 split, BMC16, prefetch on** | **4.05 ms, 4.0x** | **3.89 ms, 3.8x** | **8.40 ms, 3.8x** |

- The fp32 split lines still carry the Q-lo bug (fixed in aadbab8, re-measure queued). The timing is valid; the error is not.
- The S→P register handoff removes the shared-memory round trips. Shared memory per block drops from 20.5 KB to 5.5 KB, so more blocks are resident.
- **The mma kernel is now the default implementation**, with prefetch on at BMC16 (`ND_RETR_WMMA_IMPL=wmma` selects the older kernel).
- Roofline check: the dual read moves about 302 MB of fp16 K/V per call, 0.94 ms at the T4's 320 GB/s. At 4.92 ms it is about 5x off the bandwidth floor, so there is headroom left.

## 58. T4 end to end: the fused dual read in discovery (Devin jobs 6–7)
Discovery width probe (`scen 6, batch 24, inner 150, slots 1024`, groups base16/fewact/hidim, catch on). Seconds per generation on one T4:

| mode | head | pop 8 | pop 24 | pop 48 |
|---|---|---|---|---|
| fp32 XLA (baseline) | ace545d | 20.01 | 51.66 | not run |
| **fp32, fused mma dual, split precision** (`ND_RETR_FUSED=dual ND_RETR_WMMA_SPLIT=1`) | aaa06d2 | **11.51 (1.74x)** | **30.37 (1.70x)** | — |
| all half flags + fused wmma dual (fp16 storage) | aadbab8-era | 10.15 (1.97x) | 26.69 (1.94x) | 49.77 |

- The split run is at aaa06d2, which includes the Q-lo fix (aadbab8), so it is the full-precision fused path. `perf_gate --quality-only` with it: **PASS quality=ok**.
- The fp16 run's `perf_gate --quality-only`: **PASS quality=ok**. Its gain over split is only about 13% e2e. The fp16 storage flags carry the §57 regression elsewhere, so the **split fp32 path is the recommended opt-in**: no storage-precision change, 1.7x on discovery generations.
- The kernel itself is 3.8x (split) to 6.0x (fp16) faster than XLA's dual read (§57). The e2e ratio is lower because retrieval is only part of a generation: by Amdahl, 1.74x e2e from a 3.8x kernel implies retrieval was about 58% of the fp32 generation.
- fp16 pop 48 fits on the T4 (49.8 s/gen, 4.9x the pop-8 cost for 6x the lanes). The fused path never materialises the (B, Q, M) score tensor, which saves memory at large pop.
- Histories differ run to run because the discovery loop is stochastic (sampling). All runs stay in one band: baseline −0.72 to −0.83, split −0.76 to −0.83 (pop 8 tracks the baseline to about 3e-3), fp16 −0.70 to −0.82.
- The default is unchanged: XLA unless `ND_RETR_FUSED` is set. Turning it on by default on sm7x is an owner decision.

**Correctness fix: autodiff through the fused reads.** `fused_softmax_read` and `fused_dual_read` had no derivative rules. Anything that differentiates the agent loss through `apply_rule` with `ND_RETR_FUSED` on failed with "Linearization failed", including `meta_train.inner_update` and `inner_update_adam`. Discovery's restructured inner step applies the rule outside `jax.grad`, so the T4 runs above were unaffected.
- The fix wraps both reads in `custom_jvp`, like `_attend_fused_core`. Tangents come from an XLA reference (`reference_softmax_read`, and a new `reference_dual_read`). Under `jax.grad` the primal is the reference too, so gradients equal the XLA path's.
- A pure forward pass still runs the kernel.
- New `check_rule_grad` in `bench/test_fused_retrieval.py`: the gradient through 3 `apply_rule` steps, fused (interpret) vs XLA, matches within 1e-4 relative; it fails on the old module. Full test: PASS.

## 59. T4 jobs 9–10: split precision confirmed, launch-bounds tuning, Q tiling, gate-shape A/B
**Kernel probe at f0506b3** (B=1152, Q=80, M=1024; mma kernel, BMC16, prefetch on). Speedups are against XLA at the same precision.

| mode / knob | single | proj28 | dual | tiled Q=200 (B=288, 3 grid-y tiles) |
|---|---|---|---|---|
| fp32 split, MINB1 | 4.41 ms, 3.56x | 3.85 ms, 3.81x | 8.29 ms, 3.80x | 3.14 ms, 2.73x |
| **fp32 split, MINB2** | 4.39 ms | 3.90 ms | **7.14 ms, 4.42x** | 3.14 ms |
| fp32 split, FASTEXP | 4.21 ms | 3.78 ms | 8.05 ms | 3.09 ms |
| fp32 split, DBUF | 4.35 ms | 4.23 ms | 8.17 ms | 3.14 ms |
| fp16, MINB1 | 2.69 ms, 5.07x | 3.31 ms | 5.57 ms, 5.33x | 2.13 ms |
| fp16, MINB3 + FASTEXP | 2.64 ms | 3.31 ms | **5.25 ms, 5.65x** | 2.16 ms |
| fp16, MINB3 / MINB4 | 2.66 / 2.70 ms | 3.33 / 3.34 ms | 5.63 / **18.4 ms (spills)** | 2.14 / 2.12 ms |
| fp16, FASTEXP / DBUF / BMC32+DBUF / BMC8 | 2.64 / 2.68 / 2.77 / 3.16 ms | — | 6.52 / 7.28 / 8.36 / 6.64 ms | — |

- **The split-precision fix works on the GPU.** fp32 split max error is about 2e-5 on every kind (invz relative error 1.2e-5, maxsim 2e-5), against 5e-4 for fp16. Before the aadbab8 fix it was 2.9e-3.
  - It is not bitwise fp32: the error is about 5x the 4e-6 the numpy emulation predicted. A likely cause is the tensor cores' non-IEEE fp32 accumulation (truncating alignment); this is not verified.
  - `perf_gate --quality-only` passes with it (§58).
- The Q-tiled launch (Q=200 over 3 grid-y tiles) matches the reference on both precisions.
- **New default: `MINB=2` for the fp32 split dual read**, 8.29 → 7.14 ms (14%). Everything else keeps `MINB=1`:
  - the fp16 knobs move within the run-to-run noise (fp16 dual MINB1 was 4.92 ms in job 7 and 5.57 ms here);
  - fp16 dual at MINB4 spills, 3.5x slower;
  - DBUF and FASTEXP are not adopted. FASTEXP also changes the exp rounding, so it would not be the fp32 path's semantics anyway.

**`perf_gate` A/B at the gate shape (job 10, 3 runs each, T4).**

| mode | discrete tps | continuous tps | verdict |
|---|---|---|---|
| base (XLA fp32) | 112.0k / 112.6k / 113.7k | 43.6k / 39.2k / 38.9k | PASS ok |
| fused dual, fp32 split | 112.7k / 105.9k / 115.1k | 37.8k / 38.5k / 38.7k | PASS ok |
| fused dual + fp16 storage flags | 67.3k / 58.7k / 63.6k | 41.9k / 40.3k / 40.0k | PASS ok |

At the gate's small shape (B=64), the fused fp32 read is neutral and the fp16 storage flags cost about 43% on discrete (§57). The fused kernels pay off at the discovery shape (§58: 1.7x per generation).

## 60. T4 profile of discovery with the fused dual read (Devin job 8; `gpu_profile --hlo 1`, pop 8)
`gpu_profile --hlo 1` now attributes each top kernel to its HLO op and jax `op_name` (`PROFILE_SRC`). Command buffers are off in the profiler (§47), and `--hlo` disables the compile cache, so the traced span includes recompiles. Device busy time is the number to use: **9.2 s/gen for split fp32** (wall 11.5 s/gen in §58) and **8.0 s/gen for fp16**.

| share of busy time | fp32 split fused | fp16 fused |
|---|---|---|
| `nd_retr` (fused dual read; 2432 calls / 2 gens) | **23.1%** (1.75 ms/call) | 13.7% (0.90 ms/call) |
| GEMMs (all fp32 SIMT `volta_sgemm_*` / magma) | 36.4% | 41.2% |
| fusions | 39.4% | 43.7% |
| scatter + copy | 1.1% | 1.4% |

- The XLA retrieval kernels of §47 (`sgemm_128x32_tn` similarity, the exponential-reduce softmax fusions, the readout GEMMs) are gone. Calls by program:
  - the dual read: 79% in `jit_popfitness`, 18% in `jit_fitness`, 2% in Catch;
  - the remaining retrieval GEMMs: `bqk,btk->bqt` (written-row similarity) and `bqt,btv->bqv` (`merge_written`), each ≤1%.
- **The GEMM share is the agent and rule dense layers** (`...i,io->...o`, their `jvp`, and the backprop `transpose(jvp(...))`), spread over many einsums.
  - `sgemm_64x64_nn` 10.6% (27.5k calls, 71 µs), `128x64_nn` 5.7% (117 µs), `128x32_nn` 3.6%, and many small sliced kernels (6–27 µs).
  - No single einsum is above about 2% of busy time.
  - These GEMMs are near the T4's fp32 bandwidth/compute balance (K≈64–100 contractions), so fp16 split GEMMs would gain well under 2x on this share.
- **Fusions:** largest are the `while/body/concatenate` transposes (`loop_transpose_fusion_*`, about 6% together), a `cond/branch_1_fun/add` family (about 1.5% each), and many 3–8 µs elementwise kernels with 28k–80k calls.
- About 595k kernels per generation, mean 15.5 µs. Measured wall is 11.5 s/gen against 9.2 s busy, so up to about 2.3 s/gen (20%) is gaps. Job 12 measures them (`PROFILE_GAPS`) and A/Bs XLA command buffers with WHILE/CONDITIONAL.
- **Next target, by this profile:** the dual-read kernel itself (23% for fp32 split). ptxas sm_75 explains the `MINB=2` gain (§59): 202 registers means 1 block (5 warps) per SM; 168 allows 2.
- **Job 12: idle gaps and command buffers.** `PROFILE_GAPS` over the job 8 split trace, 2 generations:
  - < 10 µs: 3.31 s over 1.08M gaps;
  - 10–100 µs: 1.57 s (108k);
  - 0.1–1 ms: 0.71 s;
  - 1–100 ms: 1.92 s;
  - ≥ 100 ms: 66 s in 12 gaps (the `--hlo` recompiles).

  The sub-millisecond gaps come to **about 2.8 s/gen**. That matches wall (11.5 s/gen) minus busy (9.2 s/gen), so the idle fifth of a generation is kernel-to-kernel latency across about 595k kernels/gen, not host work.

  XLA command buffers with WHILE/CONDITIONAL do not remove it: 11.76 s/gen vs 11.57 default at pop 8, identical histories. Cutting this needs fewer kernels per env/inner step, i.e. more fusion in the rollout and update programs, not graph capture.

## 61. Overnight follow-ups on the T4 profile (kernel count, validation, policy head)
- **`ND_GRU_FWD_UNROLL`** (f9f063b, default 1 = unchanged): the forward GRU replay scan now takes an unroll factor, matching the existing `ND_GRU_BWD_UNROLL`. `perf_gate --quality-only` with both set to 4: PASS. The T4 A/B (Devin job 15: unroll 1/4/8 at pop 8, fused split) targets the 2.8 s/gen of inter-kernel gaps (§60).
- **`batch_val_evals` on the T4** (job 15d): `jit_fitness` (the center and elite guard evals) makes 18% of the fused-read calls (§60). These are single-member programs, so they are the most latency-bound part of a generation. `batch_val_evals=True` already vmaps center and elite into one 2-member program (a rounding-level change, max-abs 2.4e-8 on CPU, §19). It had never been measured on the T4 with the fused read.
- **Negative result: slicing the policy-head GEMM to the action columns.** `policy_logits` computes all `head_dim` (44) columns of `heads`/`heads_x` and then keeps `num_actions` (4); XLA does not sink the slice into the dot. Slicing the weights first is bitwise identical on CPU (`check_cma_bitwise` f7e45a77 with and without it), but the zero-hidden validation probe got **slower**: 127 ms vs 95 ms (48 lanes × 3264 rows, 2 runs each). The 4-wide GEMM has poor efficiency and the batched slice adds a copy. The upper bound was about 2% e2e anyway, so it was not committed.

**ncu on the fused dual read (Devin job 13, Nsight Compute 2025.3, T4, B=1152 Q=80 M=1024 K=V=64, head 5e8f694 defaults).**

| | fp32 split (MINB2) | fp16 |
|---|---|---|
| duration (ncu clocks) | 11.3 ms | 9.0 ms |
| SM busy / DRAM throughput | 44% / 23% | 25% / 17% |
| occupancy (theoretical / achieved) | 31% / 31% (2 blocks: registers and smem) | 16% / 16% (1 block: registers) |
| eligible warps per scheduler | 0.40 | 0.30 |
| local-memory spill requests | 2.1M (ncu est. up to 61%) | 0 |
| shared-store bank conflicts | 6.6-way, 82% of store wavefronts (est. 52%) | 5.7-way, 82% (est. 36%) |
| top stall | — | CTA barrier, 34% of issue cycles |

Neither memory nor compute is saturated, so the kernel is latency-bound: few warps, spills, and conflicted staging stores. Fixes, all of which leave the stored values and the MMA order unchanged:
- **64-bit staging stores** (a7f8b8a). K, and V in the LDSM row-major layout, are written with one 64-bit store per thread instead of two 32-bit stores, so each half-warp covers 128 contiguous bytes.
- The default (non-LDSM) V path stores 2-byte values into a transposed layout and is 8-way conflicted. Padding cannot fix that without breaking the conflict-free fragment reads, which happen 5x as often (once per warp). The LDSM layout (row-major V, `ldmatrix.trans` reads) removes it, so LDSM is the candidate default.
- **Spills.** ptxas sm_75 shows the split dual spill (24 B at MINB2) comes from the prefetch registers. With prefetch off, MINB2 has no spill, with or without LDSM+SACC. fp16 dual with LDSM, MINB3 and prefetch off fits 128 registers with no spill (3 blocks/SM, against 1). These are in the probe for job 17.
- Job 14 (probe at 5e8f694, before the store change): the fastest fp32 split dual was **LDSM+SACC at 6.94 ms (4.54x XLA)**, against 7.14 ms for the MINB2 default. The fastest fp16 dual was the old wmma kernel at 5.84 ms (5.02x).

**`t4_confirm` rerun at 5e8f694 (Devin, T4; full log in the Devin thread).** The only FAIL is the brax/mujoco environment pin (brax 0.14.2 needs `mujoco<3.4`), which is unrelated to this work. New INFO lines:
- `ND_ROLLOUT_UNROLL=4` vs 1: 1.03–1.10x across B24–B256 (4 is already the default).
- XLA `while_loop_double_buffering`: discrete B64 0.81x, B512 1.00x. Command buffers (+WHILE,+CONDITIONAL): 0.81–0.87x. Latency-hiding scheduler: mixed (1.11x / 0.88x / 0.90x). `autotune_level=0`: mixed. **None of these XLA flags is a win**, which matches §60.
- Discovery (`disco`, t4_confirm shape): 8.70 s/gen. The `exact_engine=False` rounding check gives hist max-abs 0. **`batch_val_evals`: 8.40 s/gen (1.04x), hist max-abs 4.7e-5.**
- fp16 slot storage vs fp32: 0.89x (B64 and B256), consistent with §57.

**Jobs 15–17 (T4, heads 6fd122a/7d7bccc; full lines in the Devin thread).**

*Discovery width A/B, pop 8, fused split read* (`gpu_width --bve 0`, s/gen, two passes):

| run | pass 1 | pass 2 | hist |
|---|---|---|---|
| (a) base | 11.26 | 11.17 | −0.8302 −0.7831 −0.7617 −0.8225 |
| (b) GRU fwd+bwd unroll 4 | 11.31 | 11.19 | Δ ≤ 5e-5 |
| **(c) GRU fwd+bwd unroll 8** | **10.56** | **10.76** | −0.8294 −0.7830 −0.7611 −0.8233 (Δ ≤ 8e-4) |
| (d) `--bve 1` | 11.30 | 10.06 | −0.8293 −0.7830 −0.7600 −0.8227 |
| (e) `--xla_gpu_enable_cublaslt=true` | 11.59 | 12.11 | identical |
| (f) `--xla_gpu_enable_while_loop_double_buffering=true` | 12.34 | 11.76 | identical |

- GRU unroll 8 is 1.05x in both passes. On the GPU it changes training rounding (XLA fuses across the unrolled steps); hist stays in band. On CPU it is bitwise (`perf_gate` quality PASS) and tps-neutral (discrete 86k/93k vs 91k/79k, interleaved). Job 18 repeats it at the new kernel defaults.
- `batch_val_evals`: one pass neutral, one 1.11x (t4_confirm: 1.04x). It changes the selection path's rounding, so it stays an owner decision.
- cublasLt and while-loop double buffering lose. XLA already emits `cublas-lt-matmul` for these GEMMs (job 8 HLO).

*The e2e read shapes* (job 16, from the job 8 HLO): every fused read in discovery is **B=1152 (`jit_popfitness`) or B=144 (`jit_fitness`), Q=32, M=1024, K=V=64**, not the probe's Q=80. Q=32 means 2 warps per block. A popfitness dual read moves B·M·(K+V)·4 B ≈ 604 MB of fp32 K/V. The job 8 profile's kernel time averages 1.75 ms per call over a mix of B=1152 and B=144 calls, which implies roughly 2 ms per B=1152 call, about 290 GB/s or roughly 90% of the T4's DRAM peak. **On that estimate the fp32 dual read in discovery is near the bandwidth roofline.** Occupancy and kernel tuning have little left to give there; fewer bytes would, either fp16 storage (§58: 1.13x more e2e, with the §57 caveats) or fewer reads. (The probe's FUSED ms times the whole `fused_dual_read` call, 3.64 ms at Q=32 in job 18, not the kernel alone.)

*Fused probe at a7f8b8a, Q=80 (job 17), ms (x XLA), max err:*

| kind | old default | best | best cfg |
|---|---|---|---|
| fp32 split dual | 8.20 (3.99x), 2.15e-5 | **7.02 (4.66x)**, 1.75e-5 | LDSM+SACC |
| fp32 split single | 4.39 (3.96x) | **3.44 (5.05x)** | LDSM, MINB3 |
| fp16 dual | 10.65 (2.75x) at MINB1 | **4.40 (6.65x)**, 5.2e-4 | LDSM, MINB3, prefetch off |
| fp16 single | 2.72 (4.98x) | **2.62 (5.17x)** | LDSM, MINB3, prefetch off |

- With prefetch off and LDSM+SACC, ncu shows **no local-memory spill** in the split dual (was 2.1M requests). Occupancy is register-limited at 31%.
- **New defaults (61844ff):** LDSM on wherever it applies; SACC on for split. At 5 warps/block: MINB3 for split single and for fp16 (prefetch off). Split dual keeps MINB2. With fewer warps (discovery's Q=32) only LDSM/SACC change. Job 18 checks the shipped defaults at Q=80 and Q=32, plus e2e and quality.

**Job 18: the new defaults on the T4 (head 61844ff).**
- Probe, shipped defaults (whole-call ms, x XLA):

  | | Q=80 single | Q=80 dual | Q=32 single | Q=32 dual |
  |---|---|---|---|---|
  | fp32 split | 3.31 (4.94x) | 7.98 (4.04x) | 2.58 (2.67x) | **3.64 (4.01x), fastest** |
  | fp16 | 2.63 (5.19x) | **4.38 (6.78x), fastest** | 2.47 (3.35x) | **3.26 (5.52x), fastest** |

  The defaults are the fastest config at the discovery shape (Q=32) for both precisions. At Q=80 they are within run-to-run noise of the best (fp32 dual: 6.94 for MINB2+DBUF in this run, while LDSM+SACC measured 7.02 in job 17). Errors are as in job 17 (split 1.75e-5 at Q=80, 2.3e-5 at Q=32; fp16 3.9e-4–5.2e-4).
- **Discovery, pop 8, fused split read: 10.36 s/gen**, one run (job 15 base at 6fd122a: 11.17 and 11.26 in two passes; the 20.01 baseline is from job 6, an earlier Devin session on the same T4). Against the 20.01 s/gen fp32 XLA baseline (§58) that is **1.93x** (was 1.74x). Hist −0.8284 −0.7826 −0.7606 −0.8238: SACC changes rounding, and the values stay in the §58 band.
- GRU unroll 8 at these defaults: 10.59 s/gen, so job 15's 1.05x **did not reproduce**. `ND_GRU_FWD_UNROLL`/`ND_GRU_BWD_UNROLL` stay opt-in at 1.
- `perf_gate --quality-only` with `ND_RETR_FUSED=dual ND_RETR_WMMA_SPLIT=1`: **PASS quality=ok**.

**Job 19: same-session interleaved A/B** (head 61844ff, pop 8, `gpu_width --bve 0`). XLA baseline 20.25 and 20.02 s/gen; fused split read 10.88 and 11.24 s/gen. Mean 20.14 → 11.06: **1.82x**. Each mode's hist is identical across its repeats (baseline −0.8276 −0.7824 −0.7607 −0.8231; fused −0.8284 −0.7826 −0.7606 −0.8238).
- Job 18's single 10.36 s/gen (1.93x) was at the fast end. The honest headline is 1.82x.
- Against job 15's base at the older kernel defaults (11.17 / 11.26), the new defaults are worth about 1–2% e2e. That is consistent with the Q=32 discovery read being bandwidth-bound: the defaults help the Q=80 and fp16 shapes far more than this one.

**Job 20: pop 24, same session** (head 61844ff, `gpu_width --pop 24 --bve 0`, one run per mode, back to back). XLA baseline **51.88** s/gen; fused split read **27.22** s/gen: **1.91x**.
- The baseline matches §58's 51.7, so the machine is comparable. The fused side improved from §58's 30.4 to 27.2 (about 11%), which is the new kernel defaults plus the LDSM/SACC/st64 work. At pop 24 the read is a larger share of the generation than at pop 8, so the kernel changes show up more e2e.
- Hist: baseline −0.8163 −0.7956 −0.7191 −0.7341; fused −0.8155 −0.7842 −0.7951 −0.8327. Gen 1 agrees to 1e-3. Later gens diverge because the ES trajectory amplifies last-bit differences in the read's summation order; this was also true at pop 8 (job 19) and is within the "stochastic anyway" allowance. The quality gate (`perf_gate --quality-only`) passes with the fused read on.
- This is one run per mode, not interleaved repeats. Pop 8's single run overstated its speedup by about 6% (job 18 vs 19), so read this as about 1.8–1.9x.

## 62. Owner decisions applied; held-out scoreboard; learned CE trust gate (discrete push, 2026-12-16)
The owner delegated the open decisions. Each call and its evidence is in `reports/decisions.md`.

**Defaults that change only float rounding (GPU):**
- `ND_RETR_FUSED` unset now means auto (ca99639). The discrete rule's reads use the dual read with the fp32 split kernel when the device has compute capability 7.x and the CUDA kernel loads. Everything else stays on XLA, including any other GPU arch (unmeasured) and every `rule_cont` read: the continuous system is unchanged unless `ND_RETR_FUSED` is set. `ND_RETR_FUSED=0` turns it off. **A/B baselines on the T4 must now set `ND_RETR_FUSED=0`** (unset is the fused arm).
- `ND_SUITE_FAST` unset now means exact on CPU and fast on GPU (`suite.default_exact`, ccec749), for final_bench, protocol_a, wave_pixel_probe and pixel_multiseed.
- CPU checks after both: `check_cma_bitwise` sha f7e45a77, fused test PASS, `check_ce_auto` ALL PASS.

**Discovery recipe: `bench/waves/round12_wave.py`** (`NANODISCO_RECIPE=new|plus|old`).
- `new`: the M1 objective, Catch out of the ranking, all 7 groups with adversarial weighting, `core_subspace_dim=0`, the CE planner at fixed α3 (not trained) with warm 2-sweep VI, and `batch_val_evals` on GPU.
- `plus`: `new`, plus the learned CE gate (below) and 2x hidim ranking scenarios.
- `old`: the round-11 objective on the same sizes and seed.
- All three ran on CPU at a tiny size. `new` and `plus` write the CE record into the rule.
- Library defaults are unchanged.

**Launcher: `bench/round12_launcher.sh`.** It runs, in order:
1. the wave;
2. the scoreboard (input vs output);
3. the P1c gate through `gate_adopt.sh`, fail-closed, with CE at deployment constants for both rules;
4. `wave_pixel_probe.py`.

It prints the checkpoint the next wave may start from. `fval_v4`/`fval_chain` are left out because they build CE-free memory.

**Held-out scoreboard: `bench/scoreboard.py A B`** (fcc891c).
- Fresh audit-seed instances of every group (all 7 by default, including hidim) × 6 families × 4 reps, K150.
- Both rules on identical env, agent and run seeds (CRN).
- The CE planner at deployment constants for both (`--ce on`, the default), or off for both.
- Per-unit cell-normalised regret deltas. Per-group and overall means get stratified-bootstrap 95% CIs on the whole-curve auc (primary), final and late.
- WIN only if the overall CI is above 0 and no group's CI is below 0. LOSS if the overall CI is below 0. Otherwise REGRESSION-IN-GROUP or NULL.
- Checks:
  - Identical rules give exactly 0 in every cell.
  - A CE-trained candidate and a gated candidate both run against a CE-free reference.
- `validation_server.run_grid` changes, so the gate can also score CE rules:
  - builds per-group CE memory when CE is on;
  - ignores the `_ce_*` provenance record when matching rule structure;
  - gives a rule without a `ce_gate` a zero gate.

**Learned CE trust gate** (674bdc9).
- Why: the planner's fixed α applies everywhere, but its measured failures are state-dependent:
  - slot saturation on pixel envs (R35/R36);
  - the early curve, before the model has data (§35);
  - standardising a near-flat Q, which amplifies noise.
- What: a rule with a `ce_gate` leaf (5 weights) scales the standardised planner Q by 2·sigmoid(f·w). The features f are a bias, log visits of the current cluster, the fraction of actions tried there, slots used / CE_SLOTS, and tanh(Q spread / max|r̂|).
- `bench/test_ce_gate.py`:
  - zero weights reproduce the ungated planner with max |diff| 0.0;
  - a −2 bias changes the curve (max |diff| 0.73);
  - discovery trains it as a zero-initialised head key.
- `train_scen_per_group` now also takes a per-group dict, e.g. `{"hidim": 12}`.
- Defaults are bitwise: sha f7e45a77, `check_ce_auto` ALL PASS.

**Profiler** (776ddfa). `gpu_profile --hlo 1` prints `PROFILE_REGION` lines: device time and launches per loop nesting.

**Proxy kernel counts per discrete inner step** (CPU HLO, `perf_counts` metric): about 770.

| region | kernels/step | share |
|---|---|---|
| rollout loop (20 env steps, unrolled 4x: 5 trips × 66 ops) | ≈330 | 43% |
| top-level update | ≈280 | 36% |
| GRU backward scan (20 trips × 7 ops) | ≈140 | 18% |

The T4 region profile (Devin job 21) decides which to fuse.

## 63. T4 job 21: fused-read auto default, region profile, scoreboard on GPU (head 91d703d)

**Fused dual read, auto default** (ca99639). `gpu_width --pops 8 --bve 0`, interleaved, s/gen:

| run | `ND_RETR_FUSED=0` | unset (auto) |
|---|---|---|
| 1 | 20.212 | 10.796 |
| 2 | 20.20 | 10.994 |

- About **1.85x** at pop 8. Hists are identical within each mode.
- Auto turns on only for the discrete rule on cc 7.x GPUs. rule_cont call sites are unchanged.

**Region profile** (pop 8, auto fused, 2 gens).
- busy 18.28 s; mean kernel 15.4 µs.
- Device-time categories: fusion 40%, GEMM 37.5%, other 21%.
- Utilisation reads 0.198 because the `--hlo` recompile gaps (≥100 ms bucket, 67.8 s) are included. Sub-10 µs gaps total 3.1 s over 1.16M launches.

| region (by loop nesting) | share of device time | mean kernel |
|---|---|---|
| popfitness: update scan body (top level) | 20.8% | 51.7 µs |
| popfitness: fused dual read | 17.7% | 2.13 ms/call |
| popfitness: validation `cond` branch | 11.1% | 49.3 µs |
| popfitness: rollout loop body | 5.9% | 9.4 µs |
| fitness: update scan body | 5.5% | |
| fitness: rollout loop body | 4.3% | 3.8 µs |
| fitness: fused dual read | 3.7% | |
| popfitness: GRU backward scan | 3.1% | |
| popfitness: transpose(jvp) | 3.1% | |
| fitness: validation `cond` branch | 3.0% | |

What this shows:
- At discovery width the kernels are large: the update body averages 52 µs.
- The rollout and GRU-backward loops together take under 15% of device time. Fusing those loops (the "fused GRU kernel" idea) can win at most that share, so it is not the lever on a T4.
- The levers are the fp32 SIMT GEMMs (37.5%) and the validation branch (14% combined).
- Next A/B: split-fp16 dense (`ND_DENSE_SPLIT=1`, 4349071; CPU rel. error 8.3e-7).

**Scoreboard on the T4.**
- Setup: v10 vs v11exp, CE on, 7 groups × 6 families × 4 reps, K150, 168 paired units.
- Time: 160 s compute, 2m42s wall.

| metric | result | verdict |
|---|---|---|
| auc | +1.36% [+0.38, +2.30], wins/losses 96/72 | WIN |
| final | +0.70% [−3.06, +4.49] | REGRESSION-IN-GROUP |
| late | +0.73% [−2.31, +3.79] | NULL |

**test_ce_gate on GPU.**
- The zero gate differs from the ungated planner by 5.96e-8 on the T4. XLA fuses the extra ×1.0 differently.
- The test is still exact (0.0) on CPU. On GPU it allows ≤1e-6.
- Consequence: on GPU, scoreboard comparisons that zero-pad an ungated rule are identical only up to rounding.

## 64. T4 job 22 steps 1–2: split-fp16 dense rejected; CE gate test passes on GPU (head e43c5c8)

**`ND_DENSE_SPLIT=1` A/B.** `gpu_width --pops 8 --bve 0`, interleaved, s/gen:

| order | default (fp32 dense) | `ND_DENSE_SPLIT=1` |
|---|---|---|
| 1 | 14.232 | 55.861 |
| 2 | 24.522 | 39.489 |

- The timings are noisy:
  - `perf_gate` reported machine drift 1.81.
  - A wave arm started by mistake was probably running at the same time.
  - The default runs vary 14–25 s/gen, against 10.8–11.0 in job 21.
- Even so, the split path was slower in both interleaved pairs: 3.9x and 1.6x, about 2.1–2.6x on average.
- Why: three fp16 GEMMs plus the split/scale elementwise kernels replace one fp32 GEMM. At these shapes (hundreds of rows, 32–256 wide), T4 tensor cores do not pay for the extra passes and conversions.
- Quality: `perf_gate --quality-only` PASS. The default-mode hist is identical to job 21's auto run (bitwise, run to run).
- **Decision:** the flag stays opt-in, off. There is no rounding-safe GEMM lever left on the T4, which has no TF32. Pure fp16 GEMMs (about 1e-3 relative error) would go beyond rounding-level changes and were rejected in §55/§61.

**`test_ce_gate` on the T4:** PASS with the GPU tolerance. The −2 bias changes the curve by 0.73. The trained gate moves off zero.

**Where Step 4 ends.** Every candidate is now measured or bounded:

| candidate | outcome |
|---|---|
| fused read auto default | 1.85x (§63) |
| fused GRU / rollout loop | ≤15% of device time, not built |
| split-fp16 dense | slower, rejected |
| CE VI kernel | ≤6% (warm CE overhead, §35), not built |
| validation branch (14%) | already batched in waves via `batch_val_evals` |

So the further 1.3–1.6x is not available from kernel work at discovery width on a T4. The remaining throughput lever is algorithmic: fewer, better-chosen fitness evaluations.

## 65. Round-12 discovery on the T4 (job 22 step 3): results per arm

Setup: start v11exp, seed 1414, pop 24, 7 groups × 6 scenarios, K150, 100 iterations or 2 h (`time_limit` 7200), batched validation evals.

The arms are judged on three things, all run with CE on at deploy constants:
- the held-out scoreboard: `initial_rule` vs result, 168 paired units;
- the P1c gate;
- the pixel probe.

### `old` (round-11 objective, Catch in the ranking, no CE during search)

- **Wave:** 7210 s. Training objective went from −0.691 at the start to −0.623 for the best rule.

**Scoreboard** (97 s), positive means lower regret than the start rule:

| metric | verdict | change | wins/losses |
|---|---|---|---|
| auc | WIN | **+1.25% [+0.16, +2.41]** | 95/73 |
| final | REGRESSION-IN-GROUP | −3.03% [−7.11, +1.00] | 78/90 |
| late | NULL | −0.92% [−4.35, +2.44] | 85/83 |

- **Gate:** REJECT, futility at look 2 (z<0), 120 runs, 46 s.
- **Pixel probe** (final / peak):

| env | final | peak |
|---|---|---|
| Freeway_0 | .0097 | .0127 |
| Freeway_1 | 0 | 0 |
| Breakout_0 | 0 | .058 |
| Breakout_1 | .043 | .071 |
| Asterix_0 | .0051 | .0067 |
| SpaceInvaders_0 | 0 | .165 |
| MemoryChain_0 | .0073 | .165 |

**Reading.** The old objective buys faster early learning (auc) at the cost of end-of-run regret: final trends negative, and one group regresses with its CI below 0. The gate, which weights the end of the curve, rejects the wave. This matches the round-11 diagnosis that the legacy objective rewards early speed and Catch. It is a mixed result, not a win.

### `new` (M1 objective, no Catch, CE α3 with warm 2 sweeps during search)

**Wave:** 7216 s.
- It reached only about 45 generations of the planned 100. Generation 30 came at 4591 s, about 150 s per generation with CE on and per-scenario agent inits.
- The best rule's objective was −29.34 on the frozen z scale. The "initial −0.23" is printed before the scale exists, so the two are not comparable.
- The CE record was written into the rule.

**Launcher interruption.** The Devin session was suspended for inactivity at 16:29, during the scoreboard. The wave and checkpoint had completed, so the scoreboard, gate and probe were rerun by hand.

**Scoreboard** (97 s):

| metric | verdict | change | wins/losses |
|---|---|---|---|
| auc | REGRESSION-IN-GROUP | **+2.51% [+1.09, +3.94]** | 121/47 |
| final | REGRESSION-IN-GROUP | −1.96% [−7.94, +3.72] | 99/69 |
| late | REGRESSION-IN-GROUP | −2.40% [−7.25, +2.49] | 104/64 |

**Gate:** REJECT. No bound was crossed after 4 looks (240 runs, 63 s).

**Pixel probe:** byte-identical to the `old` arm's. That is expected, not a bug. Both gates rejected, so the launcher probes the gated seed, which falls back to the start rule (v11exp) in both arms. When a gate rejects, the probe says nothing about the wave.

**Reading, old vs new so far:**
- `new` roughly doubles the overall auc gain: +2.51% vs +1.25%. Its paired win rate is 72% vs 57%.
- Both arms trade end-of-run regret for early speed, so neither is a win under the rule set for step 5 (a held-out CI above 0 with no group regression).
- `new` also ran under half its intended generations, so it is under-searched relative to `old`.
- Which group regresses is pending: the per-group scoreboard lines have been requested.

### Per-group detail, generation speed, and the pre-registered interpolation test

**Generation speed on the T4:**

| arm | generations reached | s/gen | why |
|---|---|---|---|
| `old` | ~66 (gen 50 at 5457 s) | ~103 | — |
| `new` | ~47 (gen 30 at 4591 s) | ~150 | CE and per-scenario inits |
| `plus` | — (gen 10 at 1979 s) | ~180 | 2x hidim ranking instances |

A CPU decomposition at small shape shows no 2x from either component (CE warm-2 1.59 vs base 1.62 s/gen), so the extra cost is GPU-specific. Job 23 times the components on the T4 with `gpu_width --m1/--agent-init`.

**Per-group scoreboards** (% lower regret than the start rule, 95% CI):

| group | old auc | old final | new auc | new final | new late |
|---|---|---|---|---|---|
| base16 | +1.4 | −0.3 | **+12.0 [9.3, 14.6]** | **+16.0 [7.2, 24.4]** | +13.0 |
| chainlike | +1.7 | −2.5 | **+12.0** | **+18.9** | +19.7 |
| fewact | +2.0 | −0.5 | **+10.7** | +6.5 (n.s.) | +14.4 |
| manyact | +1.2 | +2.8 | **+9.2** | **+16.5** | +16.7 |
| biglong | +1.8 | +2.2 | **+10.1** | **+17.1** | +18.1 |
| hidim | +2.2 | −1.6 | **−13.8 [−19.9, −7.4]** | −15.2 (n.s.) | −27.9 |
| hidimlong | −1.7 | **−21.5 [−38.5, −3.2]** | **−22.6** | **−73.4 [−98.9, −50.1]** | −70.8 |

**Reading.**
- The `new` recipe is a large, clean win on all five low-dimensional groups: auc +9 to +12%, and final regret 16–19% lower on four of them, every CI far from 0. This is the biggest held-out effect any wave has produced.
- It is offset by a collapse on the two high-dimensional groups, so the equal-weight overall is only +2.5% auc and about 0 on final and late.
- `old` moves little anywhere and also hurts hidimlong.
- The adversarial weights during the wave already put hidim and hidimlong highest (0.19 and 0.25). The wave's ranking could not see the held-out hidim damage, consistent with R32's finding that hidim's per-term signal is the weakest.

**Pre-registered post-hoc test: interpolation toward the start rule.**
- Tooling: `bench/interp_rule.py` writes rule_t = start + t·(new − start), with t=0 and t=1 bitwise equal to the endpoints. `scoreboard --rep-offset` gives disjoint seed sets.
- Selection set: reps 20–23, t ∈ {0.2, 0.35, 0.5, 0.65, 0.8, 1}.
- Rule, fixed before any result is seen: take the largest t whose auc, final and late group CIs are all ≥ 0 or straddle 0. If several qualify, take the one with the highest overall auc lower bound; if none qualify, take nothing.
- Confirmation: the chosen t only, on reps 40–43. It is a WIN only if the verdict there is WIN.
- Hypothesis: the low-dimensional gains are spread over directions the hidim groups barely depend on, so a partial step keeps most of them while hidim stays within noise.

**New opt-in: `best_floor` in `cma_refine_groups`.**
- What: a non-compensatory best-rule choice. A center or elite candidate can become the wave's best only if no term's validation fitness is more than `best_floor` frozen val scales below the start rule's. If no candidate qualifies, the wave returns its start rule.
- Why: it targets the round-12 failure directly. The best choice used the uniform z-mean, under which five improving groups outvote collapsing hidim/hidimlong (R29's observation, now on held-out data).
- Default `None` stays bitwise: `check_cma_bitwise` sha f7e45a77.
- `bench/test_best_floor.py` PASS:
  - a non-binding floor (1e9) is bitwise identical to None;
  - `best_floor=0` leaves the CMA mean path untouched and rejected every candidate in the tiny run, returning the start rule.
- For real waves use a tolerance such as 0.5, since validation noise alone can put some term below the start.
- How to set it: `NANODISCO_FIDELITY='{"best_floor": 0.5}'`.

### `plus` (new + learned CE trust gate + 2x hidim ranking instances)

- **Wave:** 7320 s, CMA dim 267 (262 + `ce_gate`).
- **Gate:** REJECT, no bound crossed after 4 looks.
- **Probe:** start rule again, since the gate rejected.

**Scoreboard** (168 s), % lower regret than the start rule:

| group | auc | final | late |
|---|---|---|---|
| base16 | +9.3 [6.8, 11.8] | +13.7 | +12.3 |
| chainlike | +9.0 | +19.2 | +18.9 |
| fewact | +10.1 | +11.3 [0.9, 23.2] | +12.8 |
| manyact | +10.2 | +19.5 | +18.4 |
| biglong | +7.5 | +9.8 | +12.2 |
| hidim | **−8.7 [−16.2, −1.2]** | −34.9 (n.s.) | −30.0 [−56.9, −1.1] |
| hidimlong | **−14.3 [−19.5, −8.7]** | −46.2 [−74.9, −18.9] | −51.5 |
| overall | **+3.29 [+1.79, +4.76]** (118/50) | −1.1 (n.s.) | −1.0 (n.s.) |

**Reading.**
- `plus` keeps the five-group gains: every low-dim CI is above 0 on all three metrics.
- It roughly halves the high-dim damage on auc compared with `new`:
  - hidim −8.7 vs −13.8;
  - hidimlong −14.3 vs −22.6;
  - hidimlong final −46 vs −73.
- Its overall auc, +3.29%, is the best of the three arms.
- Doubling hidim's ranking instances helps, as R32 predicted, but does not remove the regression. hidimlong was not doubled, and its damage is the larger.
- Not a WIN under the step-5 rule.

## 66. Round 12, step 4–5 follow-ups: cross-arm boards, deploy check, interpolation (T4 jobs 22/24, head 481adb5)

### Cross-arm scoreboards (paired, reps 0–3, B vs A, % lower regret)

| B vs A | auc overall | per-group auc | final / late | verdict |
|---|---|---|---|---|
| new vs old | +1.70 [0.25, 3.09] | low-dim +8 to +11; hidim −14.1; hidimlong −20.5 | final −3.0; hidimlong final −83 | REGRESSION-IN-GROUP |
| plus vs new | +0.43 (n.s.) | hidim +6.0; hidimlong +6.6; base16 −3.3; chainlike −3.6; biglong −3.1 | hidimlong final +20.9; biglong final −12.8 | REGRESSION-IN-GROUP |
| plus vs old | +2.19 [0.87, 3.50] | hidim −9.5; hidimlong −13.1 | — | REGRESSION-IN-GROUP |

`plus` trades a few points on three low-dim groups for a 6-point recovery on the hidim pair; it does not dominate `new`.

### Deploy suite (protocol A, round 41, deploy CE), paired final vs v11exp

| arm | AGGREGATE (norm) | significant per-env effects |
|---|---|---|
| old | +0.065 [−0.32, +0.46] | Breakout +0.0127 |
| new | −0.003 [−0.31, +0.29] | Breakout +0.0293; MNISTBandit −0.049 |
| plus | −0.147 [−0.50, +0.19] | Breakout +0.0246; FourRooms +0.0069; MNISTBandit −0.043 |

None of the full-step arms moves the deploy aggregate. (These are the gate-rejected wave outputs evaluated directly, not the gated seeds.)

### CE-off diagnostic

`new` vs v11exp with `--ce off` at both ends: LOSS, auc −16.30 [−17.92, −14.70], final −42%, late −43%. The rule found with CE in the loop relies on the planner; it should only be deployed with CE on (which is the default when the rule's CE record is present).

### Interpolation (the pre-registered test from §65)

**`new`, selection set (reps 20–23):**

| t | auc | final | late | group CI below 0 |
|---|---|---|---|---|
| **0.2** | **WIN +2.15 [1.08, 3.26]** | **WIN +4.85** | **WIN +5.80** | none |
| 0.35 | REGRESSION | NULL | NULL | hidim auc −5.68 [−10.82, −0.45] |
| 0.5 | REGRESSION | WIN +8.70 | WIN +8.82 | hidimlong auc −5.45 [−8.81, −1.75] |
| 0.65 | REGRESSION | WIN | REGRESSION | yes |
| 0.8 | REGRESSION | REGRESSION | REGRESSION | yes |
| 1 | REGRESSION | REGRESSION | REGRESSION | yes |

Rule → **t = 0.2** (the only t with no group CI below 0 on any metric).

**`new` t=0.2, confirmation (reps 40–43, disjoint seeds): VERDICT WIN.**

| metric | overall | wins / losses |
|---|---|---|
| auc | **+1.92 [+0.57, +3.16]** | 128 / 40 |
| final | **+6.23 [+1.35, +10.99]** | 105 / 63 |
| late | **+5.07 [+1.04, +8.97]** | 113 / 55 |

- auc per group: base16 +3.62, chainlike +4.27, fewact +3.36, manyact +4.11, biglong +2.28 (n.s.), hidim +0.57 [−4.47, +5.18], hidimlong −4.81 [−11.75, +1.16].
- final: no group CI below 0.
- **First pre-registered, held-out-confirmed WIN on all three metrics for any discovery output.**
- For completeness only (not part of the decision): the other t at reps 40–43 are all REGRESSION-IN-GROUP; t=1 gives auc +1.38, final −4.16.

**`plus`, selection set:** t=0.2 fails on final (fewact −29.1); **t=0.35** qualifies (auc WIN +1.86; final and late NULL, no group regression); 0.5–1 regress. Rule → t=0.35.

**`plus` t=0.35, confirmation: REGRESSION-IN-GROUP** (auc +1.31 [0.29, 2.33] with a group below 0; final +2.66 NULL; late +0.88 NULL). **Not confirmed.** `plus` at t=1, reps 40–43: auc +1.07 n.s., hidimlong final −112%.

### Reading

- The `new` direction is mostly right: a 20% step keeps roughly a third of the low-dim auc gain and more of the final/late gain, while the hidim pair stays inside noise. The step the wave itself took was ~5x too long for the high-dim groups.
- The size is modest (+1.9% auc, +6% final) and hidimlong still leans negative on auc (−4.8, CI straddles 0). Protocol A has not yet been run on the interpolated rule.
- Interpolation is a post-hoc fix. The structural fix is in the wave: `best_floor` (§65) plus more hidimlong ranking instances, so the wave's own best choice cannot trade the high-dim groups away.

## 67. T4 jobs 23 and 25: where the round-12 generation time goes; the interpolated rule passes the adoption gate

### Job 23: component timing (`bench/gpu_width.py`, pop 24, base16+fewact+hidim, 6 scenarios, inner 150, head 481adb5)

| run | flags | s/gen | vs base |
|---|---|---|---|
| 1 | base (round-11 objective, CE off) | 27.06 | 1.00x |
| 2 | CE warm 2-sweep (discovery constants) | 38.59 | **1.43x** |
| 3 | `agent_init=per_scenario` | 27.74 | 1.03x |
| 4 | full M1 + CE warm 2-sweep | 38.98 | 1.44x |

- The ~1.45x slower generations of the `new` recipe (~150 vs ~103 s/gen in round 12) are **all CE**. The M1 objective flags cost ~1–3%.
- On the CPU the same CE setting cost +6% per generation (log §35). On the T4 it costs +43%. The `decisions.md` row "CE value-iteration kernel not built (≤6%)" used the CPU figure and is wrong for the GPU; it is reopened below.
- Run 4's `hist` (≈ −21 vs ≈ −0.5) is not a bug: `term_norm=z` reports the objective in z units, so its scale differs from the raw-regret objective of runs 1–3.

### Job 25: adoption checks for `r12_new_t02` (`bench/pick_rule.py` of `r12_new_interp.pkl:interp_0.2`; head 8c09767)

**Gate (P1c, deploy CE constants, vs v11exp): ACCEPT at look 3 of 4.**

| look | units | delta | 95% CI | z (bound) |
|---|---|---|---|---|
| 1 | 30 | +0.0549 | [−0.049, +0.162] | +1.01 (4.05) |
| 2 | 60 | +0.0627 | [−0.003, +0.133] | +1.78 (2.86) |
| 3 | 90 | **+0.0849** | **[+0.034, +0.142]** | **+3.01 (2.34)** |

Wilcoxon p 0.008, worst-seed +0.146. This is the first gate ACCEPT since the gate was introduced; every full-step wave output (rounds 10–12) was rejected.

**Protocol A, fresh seed block (round 42), deploy CE, paired final vs v11exp:**

| rule | AGGREGATE (norm) | significant per-env effects |
|---|---|---|
| `r12_new_t02` | +0.021 [−0.31, +0.36] | MNISTBandit +0.0028 (+) |
| `round12_new` (full step) | **−0.459 [−0.83, −0.08]** | Freeway −0.0043, MNISTBandit −0.029, SpaceInvaders −0.069 (all −) |

- Interpolation removes the full step's deploy-suite damage, which is significant on this fresh block, and adds no significant regression of its own.
- Protocol A does not show the scoreboard gain: aggregate n.s.
- Protocol A's per-env rows have 2–4 seeds and its aggregate CI is about ±0.33, so it cannot resolve effects of the scoreboard's size. It is a no-harm check here, not a confirmation.

**Pixel probe** (one seed per env, for regressions only):

| env | `r12_new_t02` final | `pixel_v11_probe.json` final |
|---|---|---|
| Freeway 0 | 0.0104 | 0.0089 |
| Breakout 0 / 1 | 0.0433 / 0.0325 | 0.0452 / 0.0108 |
| Asterix | 0.0050 | 0.0047 |
| SpaceInvaders | 0.0594 | 0.0 |
| MemoryChain | 0.0 | 0.0073 |

No collapse anywhere.

### Decision

`r12_new_t02` met every pre-registered criterion:
- selection on reps 20–23;
- confirmation WIN on reps 40–43;
- gate ACCEPT;
- protocol A not below 0.

It becomes the discrete incumbent `artifacts/nanodisco_rule_r12w.pkl`, used with CE on at deploy constants. `v11exp` stays in the repo as the previous incumbent.

### Next speed target

On the T4, CE planning is 30% of a discovery generation (11.5 of 39 s). That makes it the largest single GPU target on the discrete side.

## 68. CE planner on the GPU: diagnosis and three opt-in variants (CPU-verified; T4 A/B queued as job 27)

**Diagnosis** (`bench/ce_microbench.py`, real discovery shapes; T4 cost modelled at 300 GB/s plus 5 µs per launch):

- **Call nesting.** `jit(vmap_pop(vmap_scen(scan over 150 windows)))`, 3456 lanes per program.
- **CE state.** 333 MB per program for base16/hidim (`ce_n` 226 MB, `ce_cent` 113 MB).
- **Main cost.** The default leader-clustering scan rewrites and re-reads the whole (B,C,F) centroid table on every step. That is 7.3 of the 9.0 GB moved per window (base16).
- **Model check.** The model gives 11.8 s/gen of CE against 11.5 s/gen measured, so the cost is bandwidth, not launches.
- **Ruled out.** A copy audit of the real program, compiled deviceless for a T4, finds no loop-carry or cond copies of any CE buffer.

**Variants.** All are opt-in. Each has an equivalence test against the pre-change code, and each was independently re-verified (SOUND).

| flag | change | outputs vs default |
|---|---|---|
| `ND_CE_LEAD_BITS=1` | All similarities are precomputed (window × window-start centroids, window Gram). The sequential part becomes an unrolled chain of integer bitmask ops on (B,) words. Only opened centroid rows are written. | Cids identical and every output bitwise equal in all tests. The guarantee is rounding-class: a census of 73k decisions finds no threshold margin below 5e-6. |
| `ND_CE_STATS=1` | Row totals are carried as a `ce_tot` leaf. The normalisation is folded into the backup, and each sweep is one batched GEMV with the sweeps unrolled. | Cids and count leaves bitwise; Q differs by rounding (≤1.6e-3, standardised units) |
| `ND_CE_CARRY=1` | In-place scatter of new centroid rows in the default scan | Bitwise identical. Superseded by `LEAD_BITS`. |

With no flag set, each test shows the jaxpr is identical to the pre-change code and the outputs are bitwise identical.

**CPU microbench** (pop 24, 6 windows, ms/window; "T4 est" is the bandwidth+launch model):

| variant | base16 CPU | base16 T4 est | fewact CPU | fewact T4 est |
|---|---|---|---|---|
| CE off | 8.7 | 0.16 | 4.3 | 0.14 |
| CE disc (default) | 336 | 32.8 | 138 | 13.3 |
| `FAST` | 152 | 7.9 | 69 | 4.3 |
| `LEAD_BITS` | 150 | 7.4 | 69 | 3.7 |
| `STATS` | 314 | 30.6 | 109 | 12.2 |
| **`LEAD_BITS`+`STATS`** | **113** | **5.2** | **60** | **2.6** |
| CE deploy (20 sweeps) | 779 | 48.0 | 349 | 21.2 |
| `LEAD_BITS`+`STATS` deploy | 623 | 20.8 | 313 | 10.6 |

- **Predicted discovery effect** of `LEAD_BITS`+`STATS` on the T4: CE overhead +11.5 → about +2 s/gen, i.e. about 1.35x per discovery generation.
- **Deploy-time CE** (scoreboard, gate, protocol A): the model predicts about 2.3x less device time.
- **Still to measure on the T4 (job 27):** the speed itself, and whether the GPU tests still pass.
- **Default decision:** `LEAD_BITS` reproduces the default's outputs bitwise in every test, so it is the candidate to become the default if the T4 confirms both the speed and the equality.

## 69. T4 job 26: `ND_CE_FAST` measured on the GPU and adopted for discovery

`bench/gpu_width.py --pops 24 --bve 1 --catch 0` (base16, fewact, hidim; 6 scenarios; inner 150). CE at discovery constants (α3, warm, 2 sweeps), run order a–g:

| run | CE setting | s/gen |
|---|---|---|
| a | off | 26.99 |
| b | default | 38.05 |
| c | `FAST` | **28.92** |
| d | default | 36.22 |
| e | `FAST` | **29.14** |
| f | `FAST`, lead only (`FAST_VI=0`) | 30.09 |
| g | `FAST`, VI only (`FAST_LEAD=0`) | 37.45 |

- **Overhead removed.** CE overhead per generation falls from +10.1 s (default, mean of b and d) to +2.0 s (`FAST`, mean of c and e). That removes 80% of it and makes a discovery generation **1.28x faster**.
- **Model confirmed.** The leader-clustering scan is almost all of the cost: run f keeps all but 1 s of the gain, while run g gets none of it. This is what the §68 bandwidth model predicted.
- **GPU nondeterminism.** The two identical default runs (b, d) give different `hist` values (−0.4810 vs −0.4824, and so on). Atomic scatters make the GPU path nondeterministic from run to run already. `FAST`'s rounding-level difference in Q, with identical cluster ids (§68), sits inside that existing noise.

**Region profile** (`gpu_profile --pop 8 --hlo 1`, 2 generations):

| | default CE | `FAST` |
|---|---|---|
| busy | 19.16 s | 17.03 s (−11%) |
| `popfitness …/while/body/while/body/jit(_where)` (the per-step centroid-table select) | 2516 ms (13.1%, 141 µs/launch) | 99.9 ms |
| fusion / GEMM share | 59.6% / 25.9% | 45.2% / 35.2% |

**Decision**
- Discovery (`bench/waves/round12_wave.py`, recipes `new` and `plus`) now sets `ND_CE_FAST=1`. It is training-time only, and its effect is at float-rounding level.
- Deployment keeps the evaluated configuration: `export_artifact.py` now writes `_ce_fast: False`, so a deployed rule uses the default planner.
- Next candidate: `ND_CE_LEAD_BITS` (§68). It gave bitwise-equal outputs on CPU, and the model puts it at or below `FAST`'s cost, so it could become the default for every path. T4 job 27 (GPU equivalence and A/B) is blocked: Devin went `out_of_quota` right after job 26 finished.

**Adopted artifact (job 26 step 1).** Export confirmed: the CE record is α3, 20 sweeps, no warm start, θ 0.9, 64 slots; sha256 301e5e5d…ec11d3. The file stays on the T4 machine (decisions.md).
