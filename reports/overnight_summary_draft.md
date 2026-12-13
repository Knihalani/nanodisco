# Overnight program summary (draft for morning message)

## Holes found and root-caused (new)
1. **Hole 6 — training distribution lacked delayed/sparse credit assignment** (CONFIRMED severe):
   procedural needle MDPs show v4 regret 4.6-12.1 vs 0.78 dense baseline. Explains
   MountainCar/DeepSea/Acrobot zero-shot failure procedurally.
2. **Hole 7 — within-chunk retrieval lag** (quantified, second-order): memory frozen within
   20-step chunks; serial fix costs 20x — rejected, documented.
3. **fp16 storage negative**: quality-neutral but only ~7% end-to-end — retrieval not bottleneck.
4. **Direction normalization IS the inversion amplifier** (hole-5 mechanism deepened):
   pi targets always unit-contrast regardless of true value contrast; noise amplified into
   full-strength wrong directions at saturation. Architectural fix implemented + staged.

## Rounds (black-box discovery waves)
- Round-6 substrate shaping: mixed-negative — catch stability improved but MDP regressed;
  single-seed pixel "breakthrough" refuted by multi-seed verification (seed luck).
- Round-9 combined gain+needle+substrate: same adverse pattern; adversarial weighting
  saturated on catch (2x cap) — trade-off partly artifactual.
- Round-10 needle curriculum (head-only): in progress
- Round-11 contrast-direction: staged

## Methodological negatives (valuable redirects)
- Substrate shaping via random-projection CMA at current budget: repeatedly trades
  MDP precision for catch stability — method does not confirm hole-zero attack.
- Never trust single-seed pixel numbers: variance dominates.
- Needle mixture without curriculum: no learning gradient (rewards never hit).
