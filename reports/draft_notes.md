# NanoDisco validation notes (draft, being filled)

## Headline heldout results (h128 deployment, K=150 inner updates, exact optimal-policy regret)

Pre-polish broad rule (bootstrap_v26broad):
| distribution | discovered modal | tuned PG modal | no-learning |
|---|---|---|---|
| deterministic | 3.92 | 9.73 | 14.20 |
| stochastic | 1.73 | 7.12 | 7.73 |
| stochastic+noisy rewards | 2.17 | 7.15 | 7.73 |

Sample efficiency: discovered at update 51 beats PG at update 150 on every distribution.

Memory ablation (det checkpoint, h128, K=100, seed50001):
- slots512 (258KB/lane): modal 2.09
- slots256 (129KB/lane): modal 2.87
- slots128 (65KB/lane): modal 5.15
- slots64 (32KB/lane): modal 6.40

Catch zero-shot transfer (pre-polish negative): degraded. Post-polish with Catch-inclusive fitness: stable 0.875 greedy eval by update ~35 (h64 matched agent, K100); PG needs ~120 updates for 1.0. Deployment config matters: agent size mismatch degrades transfer.
Interpretability: det-CMA discovered lr_mult 3.54x, slow memory decay sigmoid(3.95)~0.98, sharper policy targets.

Discovery cost: oracle bootstrap 4.5min on one T4; blackbox polish ~40min; total under 1 GPU-hour.
Rule size: ~64k params vs Disco103 754,778 (~11.7x smaller).


## Stability
Pre-polish rule degrades at long horizons (modal 2.7 -> 8.25 by update 300, det). Post-polish: plateaus stably at 3.2-4.0 through update 300. Fast convergence then saturation is the desired deployment behavior.

## bf16 compression (validated)
bf16 slots512 memory: 129KB/lane, modal 2.83 vs fp32 2.74 — half memory at essentially equal quality. bf16 slots256: 64.6KB/lane modal 3.37.
