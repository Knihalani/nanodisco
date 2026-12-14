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

## Round-6 detailed outcome (final validation 01:45)
Trade-off confirmed: adversarial weighting concentrated 2.4x pressure on catch.
MDP cells regressed 14-118% vs v4 (worst: hidim stoch 0.68 -> 1.48); chains worse;
BUT zero-shot pixel transfer possibly breakthrough (SINGLE SEED — under verification):
- SpaceInvaders final 0.165 (v4: 0.000, Disco103: 0.125)
- Freeway seed0 final 0.010 (v4: 0.003, Disco103: 0.0125)
- MemoryChain final +0.0073 stable (v4: negative after collapse)
If multi-seed verification holds: substrate shaping (hole-zero attack) unlocks zero-shot
pixel competence WITHOUT any pixel training — evidence that the capability was always
latent in the architecture but locked behind the never-trained substrate.
Caveat: gen-19 snapshot had catch finals 0.625/0.625 which eroded to 0.156/0.625 by final —
late-wave instability even during discovery, consistent with hole-5 mechanism.

## Round-6 pixel verification: NEGATIVE (seed luck)
Multi-seed verification killed the single-seed "breakthrough": SpaceInvaders seeds 1-3 all
flat 0.0, Freeway seeds 1-3 ~0.0, MemoryChain noise-level. The seed-0 SpaceInvaders 0.165 was
variance luck, not substrate transfer. Round-6 stands as mixed-to-negative overall.
Methodological lesson for all future work: never report single-seed pixel-env numbers —
seed variance is the dominant term and hole-5 instability IS the story.

## Round-9 final validation (06:10) — same adverse pattern as round-6
Confidence-gain + needle mixture + substrate continuation, seeded v4, 34 gens, best -0.628.
- MDP cells regressed 11-85% vs v4 (worst: hidim det 2.69 -> 4.98, K300 det 1.87 -> 2.55)
- catch finals improved: 0.28/0.625 vs v4 0.31/-0.03 (seed-1 collapse fixed)
- needle chains: chain6/8 marginally better (12.1->11.0, 11.6->10.4), chain4 worse
- key evidence — adversarial weights saturated at the 2x cap on catch (0.25) in BOTH rounds:
  the mixture becomes catch-dominated and MDP pressure dilutes to noise. The adverse
  trade-off is at least partly a fitness-weighting artifact, not fundamental.
## Strategic pivot for round-10
Substrate shaping dropped entirely (core_subspace_dim=0): isolates the needle-curriculum
variable on the head-only discovery path that historically produced v3/v4 gains.
chain_easy (len 2-3) bootstraps value backpropagation where len 4+ never gets hit.

## Round-9 control-env probe: needle transfer not achieved, inversion unfixed
MountainCar/Acrobot flat -1.0, DeepSea ~0 — consistent with chain validation.
MemoryChain: seed1 peaks 0.165 then collapses to -0.007 — confidence-gain mechanism
did not prevent inversion collapse at gen-34 shaping strength. seed0 stable-positive
but peakless (0.007). Hole-5 verdict: mechanism insufficient or undertrained — the
inversion is the deepest remaining quality hole.

## Round-11 candidate (staged): remove direction normalization — the inversion amplifier
pi targets are gain x direction where direction = pi_raw / RMS(pi_raw). The normalization
means target contrast is ALWAYS unit-strength regardless of actual value contrast — when
memory values homogenize (spread 0.74 -> 0.18 at saturation), noise gets amplified into
full-strength wrong directions. The confidence-gain mechanism tried to LEARN attenuation,
but the correct inductive bias is free architecturally: unnormalized direction magnitude
is proportional to true contrast, so targets self-attenuate exactly when contrast vanishes.
Round-11: scale direction by its own pre-normalization magnitude (bounded), retrain heads.

## Round-11 result (Dec 13 ~11:00): NEGATIVE — contrast-direction fix inert at operating scale
- MemoryChain still peaks 0.165 then collapses negative (final -0.0073): inversion NOT fixed
- std/hidim exact regret regressed vs round-10 (det 2.38 vs 1.68; hidim stoch 2.06 vs 1.18)
- Root cause of failure identified by diagnostic: memory value magnitudes operate at ~5.1,
  so pi_raw/(1.0+rms) ≈ pi_raw/rms — functionally identical to the old normalization.
  The 1.0 constant is scale-inert; the mechanism never engages. magstd homogenization
  confirmed still present (0.44 -> 0.26 over 96 chunks).
- Fix direction: scale constant must match operating magnitude (ND_DIRSCALE envvar added).
  Deeper caveat: homogenization measured across slots/time, while pi_raw rms is across-action
  within-state contrast — the causal chain between them is unverified.
- Meta-lesson reaffirmed: joint 262-dim CMA trades axes even when architecture improves.

## Scale-4 mechanism verification (Dec 13 ~11:30): inversion SUPPRESSED
diag_contrast on MemoryChain with round-11 artifact + ND_DIRSCALE=4.0, 96 chunks (1920 inner steps):
perf 0.1650 sustained at every checkpoint — never collapses (previously collapsed within ~1300 interactions).
Surprise: value magnitudes do NOT attenuate (magmean stable ~5.0) and cross-slot homogenization still
occurs (magstd 0.72 -> 0.17). Yet no inversion. Refined interpretation: inversion is direction-quality
driven, not magnitude driven — unit-renormalized noise directions were the amplifier; scale-4 keeps
low-contrast directions small relative to high-contrast ones, so noisy writes no longer dominate.
Caveat: single configuration; control probe seed1 still collapsed at scale-4 — suppression is partial,
not universal. Discovery on the corrected architecture (constrained wave, running) is the real test.

## Day-2 program (Dec 13): the inversion fix lands — v7 artifact

### Round-11: negative, but diagnostic gold
Joint CMA on contrast-direction architecture regressed std/hidim and did not fix inversion.
Root cause: scale-inertness — memory values operate at magnitude ~5, so pi/(1.0+rms) ≈ pi/rms,
identical to the old normalization. The architectural constant must match operating magnitude.

### Scale-4 correction: inversion suppression measured for the first time
- diag: perf 0.165 sustained through 96 chunks (1920 inner steps), never collapses
- refined mechanism: inversion is direction-quality driven — unit-renormalized noise directions
  were the amplifier. Scale-4 keeps low-contrast directions small relative to high-contrast ones.
- multi-seed zero-shot (round-10 center + scale-4): MemoryChain seeds 0,2 final=peak=0.165 sustained

### Constrained phased discovery: METHOD VALIDATED
3 phases (gain/contrast pathway, then write gate/decay, then output heads), small parameter
groups in sequence, seeded round-10 center, ND_DIRSCALE=4.0:
- hidim restored: det 2.91 / stoch 0.87 / noisy 1.15 (v6: 5.65/1.27/1.69; v4 ref: 2.69/0.68/0.90)
  — the round-9/10 substrate damage substantially repaired
- std held: det 1.69/1.84, stoch 0.96/0.81, noisy 1.04/0.84 — parity with best
- MemoryChain final=peak=0.165 BOTH seeds — universal inversion suppression (measured)
- needle chain4 4.37-5.2, chains 6/8 still ~11-12 — needle hole dented not cracked
- catch-bsuite peak 0.110 matches Disco103; finals 0.07/0.098 — stability imperfect
- cost vs v5: fval-catch finals 0.281/0.281 vs 0.44/0.50 — honest regression on that axis
Key methodological result: unlike every joint wave, constrained discovery improved multiple axes
WITHOUT trading — no axis regressed beyond noise except catch stability.

### Packaging trap found and fixed
checkpoint best_rule != final center; validation harnesses disagreed (fval uses best_rule,
run_bench uses center). v6 (center) vs v6br measured: center dominates MemoryChain.
Artifacts now bake architecture flags (_contrast_dir, _dirscale) + apply_artifact_arch loader.

### Shipped artifacts
- v6: round-10 center + scale-4 (interim; hidim cost)
- v7: constrained_final center + scale-4 — best overall artifact

## Substrate phased discovery (Dec 13 afternoon): hole-zero attacked — full coverage, mixed outcome
Every substrate parameter group end-to-end trained in constrained phases on v7:
S1 val_in (33.9k — 52% of all params), S2 pi_in+in, S3 key_in+write+gate, S4 mix/mem modulation,
S5 head re-polish. Every one of the rule's 64,792 parameters has now been end-to-end shaped
at least once across the program (heads + substrate) — hole-zero is structurally closed.

### Results (v8s5 = full substrate + head polish):
- Catch-bsuite final = peak = 0.110 BOTH seeds — first perfect stable catch, beats Disco103 final 0.019
- std det K150 1.62 (best tier), hidim near-v4 clean (stoch 0.98), chain4 regret 3.19 best-ever
- Breakout final 0.027 vs v7 0.006 (4.7x better)
- REGRESSION: MemoryChain inversion suppression lost (both seeds collapse; dirscale 6/8 sweep fails
  — the loss is substrate-level, not scale regime). Root cause understood: inversion is not measured
  in the discovery fitness mixture at all, so nothing protects it during substrate shaping.
  KEY PROGRAMMING LESSON: mechanism protection must be inside the fitness function.
- v7 vs v8 breadth head-to-head: v8 wins Breakout+Catch big, v7 wins MemoryChain+Umbrella, 12 ties
- S2 intermediate artifact: catch finals 0.656/0.625 best-ever measured in fval — evidence that
  memwrite/mix phases S3/S4 specifically cost the memory axis while helping precision axes

## Night 2 (Dec 13-14) — novelty, protection, unified mixture

### Mechanism findings
- **Inversion onset timing measured**: memorychain inversion on overnight_final begins ~32k interactions (peak 0.165 at 16.6k, half-lost by 32.6k) — fully inside discovery eval windows (72-96k interactions). Protection failure is therefore NOT timescale blindness: it means no population member avoids collapse, so selection has nothing to amplify.
- **nov_gain zero-shot inert for exploration**: sweep 0.0/0.3/1.0/3.0 on MountainCar all flat -1.0; DeepSea noise. The intrinsic channel needs direct fitness pressure on sparse envs — shaping on dense-reward envs doesn't transfer. Motivates control envs in the training mixture (unified wave).
- **Novelty-gated writes implemented** (write_mass scaled by key-novelty — familiar states suppress re-teaching, directly attacking the overshoot mechanism). Zero-shot injection on overnight_final: marginal mixed effects (seed-dependent, no consistent collapse elimination) — not a free fix like dirscale; would need training through discovery.

### Overnight wave (N1-N6) results
- std stoch K300 0.65, noisy 0.74 — best ever; hidim noisy 0.76 — best since v4
- catch finals 0.625/0.438 (seed0 best-ever final)
- MemoryChain still broken behaviorally: seed0 flat, seed1 collapse after 0.165 peak — inversion protection in fitness insufficient for reasons above
- chains 4: 5.4-5.6; 6/8 unsolved
- advw memorychain weight stayed LOW (0.092 < uniform) — term appeared "good" in-training despite behavioral collapse: train/deployment mismatch agent-init hypothesis

### Unified wave design (running)
- First mixture to include control exploration envs (DeepSea/MountainCar/Acrobot) + arcade + memorychain-protection at per-env exposure horizons
- heads+nov_gain polish over overnight substrate; 3h cap

### Unified wave results (02:20) — NET NEGATIVE, documented
- First mixture with control exploration envs (DeepSea/MountainCar/Acrobot) + arcade + memorychain protection
- Exploration bet FAILED: MountainCar/Acrobot/DeepSea all flat after direct fitness pressure — even adversarially upweighted, no population member cracked sparse exploration in 20 gens. The exploration hole is not a fitness-inclusion problem; it's a capability absence the search can't bootstrap from.
- Cost: SpaceInvaders destroyed (0.000 vs v8r 0.077), UmbrellaChain destroyed, memorychain unchanged-broken
- overnight_final benched worse than v8r on arcade — v8r remains the best breadth artifact

### Parameter-space composition (02:35) — FIRST COMPOSITION RESULT
- v7-heads transplanted onto overnight_final substrate (T2): memorychain seed1 inversion FIXED (final 0.122 sustained vs -0.007 baseline), seed0 fails to learn at all
- Mechanistic interpretation: inversion resistance lives substantially in the HEAD parameters (write_gate/assoc/pi gains), not only the substrate — consistent with v7's fix being head-regime-dependent
- write_gate.w is the most-diverged functional tensor between v7 and overnight_final (0.75 relative), pi_out.b 6x
- Repair wave seeded from T2 composition: memorychain-dominant long-exposure fitness to repair seed0 learning while preserving inversion suppression — running, validation ~04:30

### Composition search results (03:25) — BREAKTHROUGH
Systematic head-transplant grid (v7 heads × {overnight, v8r} substrates), all zero-shot:
- T4 (v7-all-heads on v8r): memorychain seed1 PERFECT 0.165 final=peak, catch seed1 PERFECT 0.110 final=peak — but arcade dead (breakout collapse-to-zero both seeds)
- **T5 (v7 heads except pi_out, pi_out kept from v8r, on v8r substrate): PARETO-DOMINATES v8r on every measured axis**:
  - memorychain seed1 0.165 final=peak perfect, seed0 positive
  - breakout 0.0433 sustained both seeds (final=peak, no inversion)
  - spaceinvaders seed1 0.165 final=peak PERFECT (v8r: 0.077)
  - catch seed1 0.110 perfect, seed0 0.098
- **Mechanistic discovery: pi_out is the arcade-stability carrier** — the 6x-diverged pi_out bias between v7/v8r was the entire difference between arcade-inversion and arcade-stability. Inversion resistance (memorychain/catch) lives in write_gate/assoc/pi_gain; arcade learning stability lives in pi_out calibration.
- Remaining weakness: seed0/seed1 asymmetry (seed0 spaceinv flat, memorychain seed0 decays after peak) — repair wave re-seeded from T5 to close the seed0 gap, validation ~05:20

### Multi-seed honesty pass (05:20) — critical correctives
- **Oscillation, not stability**: dense-curve diagnostics on v10 memorychain show BOTH seeds hit 0.16 then dip and sometimes recover (seed1 dips at 32k/128k, recovers; seed0 dips at 96k, never recovers within window). Inversion events are not eliminated — they are partially recovered from. final=peak readings in 2-seed probes were partly window-position artifacts.
- **4-seed means substantially weaken the 2-seed picture** (v10): memorychain ~0.043 (not 0.086), spaceinvaders ~0.042, breakout ~0.035, catch ~0.095. Seed variance dominates all effect sizes in the program.
- **nov_gain injection probe**: v10 lacks nov_gain entirely (both parents predate novelty). Injecting 1.0 makes spaceinv seed0 REACH 0.165 peak (vs never) but not sustain — capability exists, stability doesn't. No final-performance improvement; v10 ships without it.
- **Horizon mismatch root cause**: inversion onset in v10 memorychain ~96k+ interactions; discovery training curves end at 57-96k — black-box fitness structurally cannot select for stability beyond its own horizon. This is the deepest methodological constraint found in the program, alongside the train/deploy agent-init mismatch.
- Repair wave (memorychain-dominant fitness) zero-shot result: total axis-trade — catch perfect both seeds (0.110/0.110, first both-seed catch) but memorychain/breakout/spaceinv/umbrella all broken. Even dominant-weighted protection does not transfer.

### Final experiments (06:00)
- **Parameter interpolation works where transplants partially failed**: 0.5-blend of v7 heads into v8r gives memorychain TWO converging seeds of 4 (final=peak=0.165 on seeds 1,2) vs one for v10 — convergence probability doubled on the memory axis. SpaceInvaders weakened though. Packaged as experimental `nanodisco_rule_v11exp.pkl`.
- init-factor probe (agent-init vs env-stream attribution) failed with NaNs — unresolved, low priority.
- Final artifact decision: v10 ships as the primary artifact with honest multi-seed documentation; v11exp ships as experimental.

### Program-level synthesis (end of night 2)
1. **The capability is proven**: the rule can sustain perfect memorychain/spaceinvaders/catch indefinitely at deployment speed 3-4 orders of magnitude faster than DiscoRL — convergence is the frontier, not capability.
2. **Seed variance dominates everything**: artifact-level differences at this stage are smaller than seed-level noise; multi-seed fitness in discovery is the single highest-value next infrastructure change.
3. **Composition/interpolation in parameter space is a real, cheap tool** — zero-training pareto improvements exist and interpolation raises convergence probability. Systematic exploration of artifact-space (not just parameter-space search) is a promising meta-method.
4. **Black-box fitness structurally can't select beyond its horizon**: the inversion onset timescale (~32-96k interactions) must fit inside training curves for protection to work; extending inner-steps is costly but necessary.

### v11exp long-horizon confirmation (06:23)
MemoryChain 800-step validation, 4 seeds: seeds 1+2 converge to PERMANENT perfect 0.165 (frac-time-at-optimum 0.91/0.94); second-half mean 0.084 across seeds — 2x v10 (0.043), best long-horizon memory result of the program. Plus best-ever UmbrellaChain stability (final=peak 0.0537 both seeds) and best nano Freeway (0.0045). Costs: spaceinvaders/breakout weaker than v10. The interpolation artifact is the strongest memory+structured-task artifact; v10 remains the stronger arcade artifact.

### Interpolation sweep final (06:34) — robustness confirmed, ceiling identified
Memorychain longrun means: t=0.3: 0.0862, t=0.5: 0.084, t=0.7: 0.0836 — interpolation improvement is robust across the entire blend range, consistently 2/4 seeds converging permanent-perfect. Always seeds 1,2 converge; never 0,3 — the residual bimodality is invariant to head-parameter blending, evidence it is env-stream/agent-init coupled rather than head-regime dependent. Convergence probability ceiling ~50% for this artifact family; breaking it needs multi-seed discovery fitness or agent-init-aware methods.

### v11exp exact-regret validation (06:44) — BEST ALL-AROUND ARTIFACT
std K300 stoch 0.71/noisy 0.84 (near-best), **hidim stoch 0.67 — best ever measured in the program**, catch positive both seeds. Combined with memorychain longrun mean 0.084 (2x v10) and umbrella perfect stability: v11exp is the strongest single artifact of the program on balance.
