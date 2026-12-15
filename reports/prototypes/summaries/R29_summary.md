# R29 (final): integrated search recipe × CMA σ

## Claim tested
The integrated recipe:
- fitness over 5 groups: base16, chainlike, manyact, fewact, hidim;
- per-group strict fitness with fixed latemin (min over the finite late entries), z-scored over the population, uniform group weights;
- 8 families rotated; fresh agent init per scenario; no catch.

(a) Does this recipe remove the large-σ hidim regression?
(b) Which σ0 in {0.075, 0.15, 0.25} gives the most REAL held-out improvement at equal compute?

## Method
**Start and search space.** v11exp via apply_artifact_arch, KEY_EMA=True, ITER_READS=1, CONTRAST_DIR on, 1024 slots. Production 262-D head subspace (HEAD_KEYS plus pi/key scale groups).

**CMA.** Own loop with production settings: CSA, rank-1 + rank-μ, μ=pop/4 log weights.
- pop 16, antithetic.
- Proxy: B8, K50, 3 scen/group. Envs rotate every 2 gens; families are offset so all 8 are covered.
- Within a search seed, all 3 σ arms share the same z-stream and env batches (CRN across arms).
- 3 search seeds × 3 arms, **10 gens each** (cut from a planned 12 to protect truth).
- Equal compute: 2.02 M transitions per gen, 20.2 M per arm-seed.

**Truth.**
- K150, B24, 8 scen/group covering all 8 families.
- 2 fresh seed sets: fresh env, agent-init and rng seeds, disjoint from search. That gives 16 paired units per group.
- Groups: the 5 search groups plus a **held-out shape never used in search: s24a6** (24 states, 6 actions, H24).
- CRN across all rules.
- Metrics: whole-curve-mean exact regret, and late-25 regret (−nanmean(vals[-25:])).
- Rules evaluated: gen-10 centres for all 9 runs, plus gen-5 centres as a trajectory check.

**CIs.**
- unitCI: bootstrap over scenarios.
- seedCI: bootstrap over the 3 search seeds.
- hierCI: both levels.
- t95 over seeds is in the raw output.
- Δ% = (rule − start)/start regret per group. **Negative = better.**

Centre distance from start after 10 gens: σ.075 2.15/2.33/2.39, σ.15 4.4–4.9, σ.25 6.8–7.3. This is random-walk scaling (step·√10), as in R26. CSA moved σ only slightly (0.075→0.068, 0.25→0.225).

## Numbers
### Arm means over 3 seeds, gen 10, Δ% regret vs start. Whole-curve mean; [hierCI].
Start regret: base16 .361, chainlike .357, manyact .455, fewact .239, hidim .426, s24a6 .424.

| group | σ.075 | σ.15 | σ.25 |
|---|---|---|---|
| base16 | −3.0 [−5.6,−0.6] | −5.9 [−9.6,−2.8] | −8.4 [−11.5,−6.0] |
| chainlike | −3.6 [−5.2,−1.9] | −4.6 [−7.1,−1.6] | −6.0 [−9.5,−2.6] |
| manyact | −4.2 [−6.3,−1.8] | −6.3 [−8.6,−4.0] | −7.2 [−11.3,−2.6] |
| fewact | −5.0 [−8.5,−1.9] | −8.8 [−15.3,−3.8] | −16.2 [−26.4,−8.0] |
| **hidim** | **+4.1** [−2.8,+9.3]; seeds +5.3 / +5.0 / +2.1 | **+9.0** [+0.8,+16.1]; seeds +8.9 / +9.9 / +8.3 | **+14.9** [+5.3,+23.7]; seeds +14.0 / +17.3 / +13.3 |
| **HELD-OUT s24a6** | −4.8 [−6.8,−3.0] | **−6.6** [−9.1,−4.4] | −5.1 [−7.2,−3.0] |
| mean of 5 search groups | −2.3 [−4.0,−0.8] | −3.3 [−5.8,−1.1] | −4.6 [−7.5,−1.8] |
| mean of all 6 groups | −2.7 [−4.2,−1.5] | −3.9 [−6.0,−2.0] | −4.6 [−7.2,−2.3] |

### Same table, late-25 regret (noisier; R27 split-half ρ≈0.19)

| group | σ.075 | σ.15 | σ.25 |
|---|---|---|---|
| hidim | +8.8 [−4.9,+19.3] | +9.0 [−6.0,+23.0] | +17.7 [+1.1,+34.7] |
| HELD-OUT s24a6 | **−4.3** [−6.9,−1.7] | −3.9 [−6.7,−1.2] | **+0.7** [−3.6,+5.7] |
| mean of 5 search groups | −0.8 | −1.1 | −2.8 (all CIs span 0) |
| mean of all 6 groups | −1.4 | −1.5 | −2.2 (all CIs span 0) |

### Paired arm differences (same seed, z-stream and envs): Δ of Δ%, [unitCI] / [hierCI]

| comparison | held-out, mean | held-out, late25 | hidim, mean | all 6, mean |
|---|---|---|---|---|
| σ.15−σ.075 | **−1.8** [−2.8,−0.8] / [−3.1,−0.6]; seeds −1.9 / −1.3 / −2.2 | +0.3 [−1.1,+1.7] | +4.9 [+1.2,+8.2] / [−0.5,+9.9] | −1.1 [−1.9,−0.4] / [−2.7,+0.4] |
| σ.25−σ.075 | −0.3 [−1.6,+1.1] | **+5.0** [+0.9,+9.9] | **+10.8** [+4.9,+16.2] / [+3.3,+17.5] | −1.9 [−3.8,−0.3] / [−4.1,+0.1] |
| σ.25−σ.15 | +1.5 [+0.0,+3.1] | +4.7 [+0.7,+9.3] | +5.9 [+2.8,+8.8] / [+0.9,+11.0] | −0.8 (CI spans 0) |

### Trajectory, gen 5 → gen 10 (arm means, Δ%)

| group, metric | σ.075 | σ.15 | σ.25 |
|---|---|---|---|
| held-out s24a6, mean | −2.9 → −4.8 | −4.6 → −6.6 | **−7.4 → −5.1** |
| held-out s24a6, late25 | −1.8 → −4.3 | −2.1 → −3.9 | −4.4 → +0.7 |
| hidim, mean | +4.4 → +4.1 | +8.6 → +9.0 | +11.1 → +14.9 |
| fewact, mean | −3.0 → −5.0 | −7.7 → −8.8 | −11.8 → −16.2 |

**Search-side diagnostic.** In the search logs, the population mean on identical envs is consistently worse on hidim for the large-σ arms. σ.25 − σ.075 at gens 2–9 runs about −0.03 to −0.12 in fitness, in all 3 seeds. Every other group is equal or better. The proxy therefore SEES the hidim loss. Selection accepts it because the uniform mean of 5 z-scores lets 4 improving groups outvote 1 degrading one.

## Verdict
**(a) FALSE.** Putting hidim in the fitness, with z-normalized uniform weights, does NOT remove the large-σ hidim regression.
- hidim gets worse under every σ, monotonically in σ: +4 / +9 / +15% whole-curve regret.
- σ.25 − σ.075 is +10.8% [hierCI +3.3,+17.5], consistent across all 3 seeds.
- R27 called this a coverage problem. It is not only coverage: it is an aggregation problem. The proxy detects the hidim loss, and the uniform z-mean trades it for gains on the other 4 groups.
- Fix candidates: a worst-group or soft-min aggregator over the group z-scores, or a per-group paired gate that rejects a centre whose hidim CI upper bound is below 0 (the R27 gate).

**(b) σ=0.15 gives the most real held-out improvement at 10 gens.**
- On the never-searched shape s24a6 (whole-curve mean): −6.6% vs −4.8% (σ.075) and −5.1% (σ.25). σ.15 − σ.075 is −1.8 [hierCI −3.1,−0.6], with all 3 seeds agreeing.
- On late-25 held-out, σ.15 ≈ σ.075 (−3.9 vs −4.3), while σ.25 is worse (+0.7; +5.0 vs σ.075 with unitCI excluding 0).
- σ.25 has the largest gains on the search groups and the all-6 mean, but that average hides the hidim loss and the held-out decay.
- σ.25 PEAKS EARLY: it was the best arm on held-out at gen 5 (−7.4%), then regressed by gen 10 (−5.1% mean, +0.7% late). Large σ buys fast early gains followed by drift.
- **Recommended production σ0 = 0.15.** If an early sprint is wanted, the next test is decay 0.25 → 0.1 by ~gen 5. In every case pair the σ choice with a hidim-protecting aggregator or gate, because hidim regresses at every σ.

**Positive news:** with this recipe, all arms make real gains at 10 gens. The held-out shape improves −4.8 to −6.6%, and 4 of 5 search groups improve with CIs excluding 0. Contrast R26's production σ at 4 gens with the old recipe: ≈0.

## Measured multiplier
Real held-out improvement at equal compute (10 gens, 20 M transitions per run):
- **σ.15 / σ.075 on held-out s24a6, whole-curve mean: 1.37×** (6.6/4.8). Difference −1.8 pp [−3.1,−0.6] hierCI.
- σ.15 / σ.075 on held-out, late-25: 0.92× (not significant).
- σ.25 / σ.075 on held-out: 1.06× (mean metric); worse on late-25.
- All-6 mean: σ.15 1.40×, σ.25 1.69× vs σ.075. The σ.25 figure is inflated by fewact (−16%) and comes with hidim +15%.

## Caveats
- Only 3 search seeds and 10 gens; production runs ~100 gens. Seed-level CIs from n=3 are coarse; the t95 values are in the raw output.
- Truth uses 16 units per group. The late-25 metric is noisy (R27).
- Only one held-out shape (s24a6). hidimlong and biglong were not evaluated for cost.
- Search used 3 scen per group at B8; no adversarial weighting, catch or gate. Proxy K50 vs truth K150.
- Percentages are relative to each group's start regret. hidim is the only 160-D concentrated-obs group, so "hidim protection" may also stand in for pixel-like inputs generally.
- Gen-5 rules were evaluated in a separate pass on regenerated (deterministic) bundles; CRN with the gen-10 pass is assumed, not bitwise-checked.
- CPU JAX. No repo files modified. No processes left running.

## What a T4 confirmation would need
1. Run the same 3-arm design with ≥5 seeds and ≥30 gens, at production B24 and scen 6, with all 7 groups.
2. Add 2 arms: (i) σ.15 with a soft-min group aggregator; (ii) σ decay 0.25 → 0.1.
3. Truth at K150/B24 with ≥24 scen per group, plus 2+ held-out shapes (s24a6 and a hidim variant, e.g. hidim with 6 actions). Report per-group paired CIs and seed-level CIs.
4. Accept the σ change only if hidim's delta CI is not above 0 and the held-out delta beats σ.075.

## Key scripts (~/exp/R29)
- **lib.py**: v11exp setup and the 262-D with_head. `curve_fn(g,B,slots)` = jit of lax.map over the population of a vmap over scenarios of `scan_online_inner_updates_adam_curve` (stride 5, −(0.25 soft + 0.25 hard + 0.5 modal)). `make_bundle` handles family rotation (8 FAMS), per-scenario agents, and rngs = split(seed+5). `strict()` computes the fixed latemin. Held-out G["s24a6"] = 24 states / 6 actions / H24.
- **search.py SSEED GENS**:
  ```
  Z = antithetic N(0,I) from rng(1000·sseed+gen), shared by arms
  per group: f = mean_scen strict(curves(x)); z = (f − mean)/std
  fits = mean_g z
  then standard CMA update
  ```
  Bundle seed 200000+917·rot+13·gi+7919·sseed, family offset (3rot+3gi+sseed)%8, rot = gen//2.
- **truth.py RULES TAG cells**: B24 K150 8 scen, seed 7100000+104729·ss+271·gi, all rules stacked (CRN).
- **analyze.py TAG**: per-group paired Δ%, unit / seed / hierarchical bootstraps, arm differences.
- Results are in res/ (analysis_F.txt, search_s*.pkl, truth_{F,G5}_*.pkl).
