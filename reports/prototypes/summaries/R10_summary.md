# R10 fitness signal redesign (round11 center, n=49, B16, scen6, K150, 3-4 groups + catch)

## Confirmed in code and data
- **latemin is exactly -1.0 for 100% of MDP cells.**
  - Cause: stride 5 leaves 6 of the last 8 entries NaN, and those are filled with -1.0.
  - Locations: blackbox_groups.py:171-174, 227-230, 291-294; blackbox_cma.py:141-144; blackbox_catchfocus.py:48-51.
  - The pixel version is also ~constant.
- **Catch carries 94-100% of combine() ranking variance**, and its transfer to MDP val targets is ~0.
- **NEW BUG: zero_hidden_regret_soft_hard(stride=4) only evaluates states s≡0 (mod 4).** S is divisible by 4, so soft and hard are 4-state probes.

## The production MDP component has no measurable between-candidate signal at sigma 0.08
- q2_cross = -0.003 [-0.03, 0.02].
- Test-retest rho = -0.11.

## Winner (c-z'): exact softmax-policy regret over ALL states (backward induction on the known P, R), AUC over all 31 validation points, per-group z-score across the population, catch z-scored/small

| metric | c-z' | production |
|---|---|---|
| aggregate test-retest | +0.51 [0.25, 0.71] | +0.16 |
| TR→VA rank generalization | +0.78 [0.61, 0.87] | +0.19 |
| rho vs held-out exact-regret | +0.44 | +0.02 |

- Δ vs production: +0.42 [0.07, 0.77].
- Cell level: q2_xfer 0.355 vs 0.021, about **17x equivalent evals (paired 5th percentile 8.6x)**.
- Aggregate own-retest q2: 1.33 vs 0.33 (4x).
- The time window matters most: AUC >> late-mean > last point.
- Caveat: AUC rewards learning speed, which is an objective change.
- Implied ES cos²: 0.11-0.15 vs ~0 (aligned); projected ~0.2 at full scale.

## Other results
- Diversified agent init: no effect.
- The exact-solve overhead was not timed. It is O(B·H·S²·A) per validation point and expected to be small.

## Code changes proposed
1. Fix latemin (min over finite entries) or drop it.
2. Exact policy-evaluation regret, or at least stride 1 / random states.
3. nanmean(vals) AUC.
4. Per-term z-score in combine().
5. Catch with many episodes or expected return.

## T4 confirm
- Full scale, 2-3 centers, 2x48 candidates, ~70 min per center.
- A/B CMA: 30 generations production vs c-z', held-out exact-regret suite plus the bench chain.
