# R9 low-M / fp16 / lane fidelity: M<=256 REFUTED, M512 marginal, fp16 quality-neutral
- Reduced scale: 3 groups, scen3, B16, K150, 24 cands, sigma 0.08, round11 best_rule. Noise/between variance ratio 6.0; one M1024 eval has test-retest 0.42.
- rho_sig, R2 at matched compute, and speedup per condition:

  | condition | rho_sig | R2 at matched compute | speedup [CI] |
  |---|---|---|---|
  | M1024 (ref) | 1 | 0.42 | - |
  | M512 | 0.98 | 0.47 | 1.23 [0.44, 4.45] |
  | M256 | 0.70 | 0.32 | 0.31 |
  | M128 | 0.64 | 0.29 | 0 (unreachable) |
  | B8 | - | 0.22 | worst |
  | fp16 | 0.84 [0.6, 1.24] | - | same fitness level; gain is T4 hardware only (CPU 1.7x slower) |

- Bias: lr_scale rank shift is monotone 512 -> 256 -> 128 (-0.22/-0.44/-0.54, p=0.007 at M128). Low M drifts the CMA mean the wrong way on lr.
- Absolute fitness by condition:

  | M1024 | fp16 | M512 | M256 | M128 |
  |---|---|---|---|---|
  | -0.499 | -0.500 | -0.510 | -0.526 | -0.552 |

- CRN across fidelities preserves little.
- Implication: low-slot proxy and B-reduction are dead. fp16 needs a T4 wall-time test. M512 is suggestive only.
