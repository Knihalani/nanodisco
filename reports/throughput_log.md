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
