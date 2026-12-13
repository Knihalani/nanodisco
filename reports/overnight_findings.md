# Overnight hole-fix program — findings log (Dec 12-13)

## Newly quantified holes

### Hole 6 — training distribution lacks delayed/sparse credit assignment (CONFIRMED, severe)
All training MDP families have immediate (state,action)-indexed rewards with density >= 0.05.
Nothing in discovery ever required propagating value along rewardless precise action sequences.
Empirical confirmation with procedural needle/chain MDPs (reward only for the precise final
action of a chain, deviation resets to start; random success ~0.02%/episode at length 6):
- v4 regret chain4: 4.59-6.37 | chain6: 12.07-12.14 | chain8: 11.48-11.71
- vs dense stochastic baseline regret: 0.78-0.86
The rule captures almost nothing on needle structure — 10-15x worse regret. This is the exact
procedural analog of the zero-shot MountainCar/DeepSea/Acrobot failures. Round-8 wave attacks
it by adding procedural chain families to the training mixture (never environment-specific:
random chain length, forward action, slip, embedding per instance).

### Hole 7 — within-chunk retrieval lag (quantified, second-order)
apply_rule processes each 20-step chunk with memory frozen at chunk start: retrieval at chunk
step t cannot see writes from steps 0..t-1 of the same chunk. Episodic memory therefore only
serves cross-chunk (roughly cross-episode) learning, never within-episode working memory.
Structural cost of the parallel-scan design; fixing requires serial scan at ~20x compute cost
— judged unfavorable, documented.

### fp16 memory storage — quality-neutral but NOT a speed lever (negative)
fp16 slot storage: quality same-or-better (0.844/0.637 vs fp32 0.861/0.676 std/hidim stoch
regret) but end-to-end speedup only ~7% — retrieval GEMMs are not the scan bottleneck.

## Rounds in flight
- Round-6: core-substrate discovery (hole zero), lean mixture, core_scale 0.1
- Round-7: confidence-attenuated gain inputs (hole 5), pi_gain width 37
- Round-8: needle/chain mixture (hole 6)

## Morning assembly checklist
- [ ] compare fval logs across rounds vs fval_keyema_gen20 (v4 baselines)
- [ ] chain/needle regret per round (logs/chain_*.log) vs v4 baseline 4.6/12.1/11.6
- [ ] pixel probes per round (bench/pixel_*_probe.json)
- [ ] zero-shot control envs (MountainCar/Acrobot/DeepSea) via nano_full_suite on round-8 artifact — key evidence for hole-6 fix
- [ ] catch regression check (positive onset + finals)
- [ ] package best as v5, throughput re-measure, report + push
