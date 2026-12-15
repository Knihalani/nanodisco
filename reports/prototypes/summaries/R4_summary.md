# R4 optimizer A/B (round10 best_rule start, 3 groups, pop16 scen3 B12 K50, 12 gens, 3 seeds, equal cell-run budget; held-out CRN-paired)

## Held-out K=50 (the training objective)
- Gain at gen 12:

  | arm | gain [CI] |
  |---|---|
  | cma | +0.0267 [.021, .033] |
  | ridge | +0.0274 |
  | gsub (TB=1 meta-grad top-6 SVD subspace ES) | +0.0328 |
  | randwalk null | +0.004 |

- gsub/cma: 1.88x [1.40, 2.67] at gen 4; 1.23x [1.05, 1.44] at gen 12.
- Compute to match CMA's 12-gen gain: **gsub 3.2x [1.3, 4.1]**, ridge 1.1x.

## Held-out K=150 (horizon transfer)

| arm | gain |
|---|---|
| cma | +0.0102 |
| ridge | +0.0096 |
| gsub | +0.0039 [-0.007, 0.014] |

- One gsub seed regressed on det/det_dense. gsub peaks at gen 4, then degrades. Its gains are horizon-specific.

## Verdicts
- **Ridge trust-region ES: REFUTED** (1.02x). Its fitted slope signal is ≈ residual.
- **gsub: PARTIAL.** It is fast early on the training objective but not robust at K150. The test with train K = eval K = 150 is missing.
- **CMA does make real progress** vs the random-walk null (+0.027 vs +0.004).

## Diagnostics
- CMA displacement is ~85-90% random walk.
- Cross-seed direction cosine: gsub 0.25-0.42, cma 0.03-0.10.
- TB=1 gradient coherence: 0.4-0.6 on non-chain cells, but **0-0.11 on chain families**.

## Pitfalls
- Different vmap pop sizes give bitwise-different results. Pair against the start inside the same call.
- families[i%len] again.

## T4 confirm
- gsub vs cma with train = eval K150, full groups, 10 gens x 3 seeds (~5.7 T4-h).
- Ablations: std 0.1; drop incoherent cells; hybrid (gsub 4-5 gens, then CMA).
