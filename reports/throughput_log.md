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
