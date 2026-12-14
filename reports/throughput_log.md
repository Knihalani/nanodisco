# Throughput log

Measured on CPU (4 vCPU shared cloud container, jax 0.12.1) with `bench/perf_gate.py`.
No T4 numbers here. Timing noise between identical runs is about ±30% (see `machine_drift`
and `ref_probe` in the gate output), so only speedups well above 1.5x are meaningful.

## Baseline (unmodified code)
- discrete (batch 16, 8 inner steps, horizon 20, rule v1): ~40-45k transitions/s
- continuous (batch 16, 8 inner steps x 2 epochs, cbandit+cmemory, geomean): ~15-20k transitions/s
