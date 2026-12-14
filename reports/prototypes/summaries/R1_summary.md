# R1 variance components (round11 center, D=262, 48 cands, exact production replica; matches logged initial to 2e-5)

## Selection is close to random
- The production objective is ~93% noise: R = corr²(est, true) = 0.067 (rho 0.26), noise/signal 14x.
- Test-retest Spearman of the full production fitness is 0.04 [-0.10, 0.20]. Selection is essentially random.

## Catch dominates
- Catch carries 97% of between-candidate fitness variance and 93% of true-signal variance.
  - Weight 0.25; candidate SD ~0.098 vs 0.004-0.028 for MDP groups; ONE seed per generation.
  - Single-seed reliability 0.064.
- The MDP groups carry ~3% of selection pressure.

## Cheapest lever: 16 catch seeds
- Catch averaged over 16 seeds (vmapped) gives R x6.8 [4.8, 9.5] for ~+5% compute.
- Catch costs ~0.3% per candidate on CPU and <=2.4% of scan depth on GPU.

## K50 instead of K150
- No measurable reliability loss on the production objective.
- K50 signal corr with K150: 0.6-0.8 on most groups, ~0 on manyact. K100: 0.9-1.0.

## Recommended budget-neutral allocation
- S6 B24 K50, lambda~62 (mu 15), 16 catch seeds.
- R x7.0 [4.7, 12.8] (measured); Q² x18.6 [12.6, 34.1] (model, includes lambda); fixed-sigma progress ~4.3x.
- MDP-only objective: K50 + lambda reinvest gives Q² >=1.6x (lower bound), point 4x.

## Refuted
- Successive halving loses to flat allocation: SH Q² 8-18x vs flat 39x. Cheap screens are about as informative as full fidelity.
- "More scenarios, fewer members" (S12/lambda12): 0.47x.
- S1-S3 halve R on the MDP-only objective.
- B8 is unresolved; do not trust it.

## Variance structure
- Noise is mostly rollout-rng chaos. The candidate x MDP-instance term is ~0 except hidim.
- Noise scales 1/S.
- Signal is group-specific: the cross-group candidate main effect is ~0.

## Bugs confirmed
- (a) The families[i%8] bug: chain/chain_hard and the chain_boost curriculum are never evaluated in round10/11.
- (b) Center/elite val uses a single catch seed (7777), so best-tracking is noise.

## Recommendations
- z-score terms per group before the adversarial weights.
- Rotate the family offset.
- Evaluate elite/center val with >=16 catch seeds.
- Recompute CMA constants for the new lambda.

## T4 confirm
- A/B waves of production vs catch x16 vs K50/lambda62/catch x16, 2 seeds each, scored by a high-fidelity held-out eval (>=16 catch seeds, S>=12).
