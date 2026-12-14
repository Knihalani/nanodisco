# Throughput log

Measured on CPU (4 vCPU shared cloud container, jax 0.12.1) with `bench/perf_gate.py`.
No T4 numbers here. Timing noise between identical runs is about ±30% (see `machine_drift`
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
