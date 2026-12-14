# R3: CRN pairing factor + wave lineage audit

Source: cloud session session_01YBqayYsynGgaANLmJkdvbK.

## Setup
- Metric: final regret, K150, slots 1024. Fresh seeds that collide with no discovery/fval seed.
- Grid: 5 groups × 6 families, 2-4 reps.

## Q1: CRN pairing factor (Var_ind / Var_CRN). PARTIAL, low end of the claim
- Geo-mean ≈2.8x raw (per pair 1.9-4.0, CIs ~[1.3, 12]); ≈2.1x normalised.
- Almost all of it comes from sharing env instances. Sharing agent init and rng adds only 1.0-1.3x (chaos).
- Against current fval practice (env-shared) the additional factor is ~1.3x.
- σ=0.08 neighbours: 1.3-2.2x.
- Within-cell correlation of init vs center under CRN is 0.64-0.83. The 0.998 figure does NOT hold at the final metric.

## Q2: lineage audit. STRONGLY supports "noise/selection-limited"
Δ(best) is the fresh-seed, CRN-paired improvement over the wave's initial rule, normalised.

| wave | log claim | Δ(best) | verdict |
|---|---|---|---|
| keyema | +2.9% | +9.2% [+4.1, +15.1] | REAL (hidim +22%) |
| round9 | +6.1% | -17.2% | REGRESSION |
| round10 | +6.4% | center +5.7% [+1.4, +9.4] (89/120 units won) | real, small (hidim -17%) |
| round11 | +4.8% | -8.2% | REGRESSION |
| coresub | +5.1% | -19.2% | REGRESSION |
| coresub2 | +2.2% | -4.2% | null / slight regression |

- The log claims are indistinguishable from the max-of-N noisy-evals null, except for the 2 real waves.
- The rule "claim > the null's 95th percentile ⇒ real" classified 6/6 waves correctly.
- Fraction of wave-hours producing a real held-out gain: ≈24% (2/6; CI 4-78%).
- Chaining compounded the damage: round10 was built on round9's regression, and round11 on round10.
- A fresh-seed CRN gate at the end of each wave costs ~1-2 T4-min. It would have rejected 4/6 waves. Inferred
  hygiene multiplier: ~2-4x on GPU-hours per real improvement.
- Center ≈ best in sign 6/6, so best-on-fixed-val adds nothing.

## Caveats
- The metric is not the wave fitness: no catch, biglong/hidimlong, chain_easy/hard, pixel.
- n is small.
- fval_v4 may have run round11 without CONTRAST_DIR.
