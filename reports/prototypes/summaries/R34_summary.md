# R34 summary: does discovery co-adapt with CE at fixed α = 3?

*Saved verbatim from the R34 session's report (2026-12-15). Scripts: `reports/prototypes/R34/`.*

## Bottom line
- **Co-adaptation is real but small.** FIX3 (discovered with CE at fixed α = 3, deployed with CE α3) beats OFF (CE-free discovery, CE α3 added at deployment).
  - all-7 whole-curve: **−1.7 pp of start-off regret [hier −3.1, −0.3]**. All 5 seeds are negative: −0.3 / −1.5 / −2.0 / −1.0 / −3.5.
  - late-25: **−5.8 pp [−10.2, −2.4]**. All 5 seeds are negative.
  - mean of the 5 search groups: −1.5 [−2.8, −0.1].
  - held-out pair: −2.2 [−4.8, +0.5]. hidimlong −4.3 [−9.4, +0.3]; s24a6 is null at −0.0 [−2.4, +2.5].
- **This confirms R33's direction and resolves it.** R33 had trained α, 3 seeds and 15 gens, and got −1.2 [−2.9, +1.0] whole and −4.4 [−8.0, +0.1] late.
- **The effect is small next to CE itself.** CE bolted onto the OFF rule gives −16.4 pp [−19.9, −13.0]; co-adaptation adds −1.7 on top, about 10% more.
- **Discovery adds to CE only in the FIX3 arm, and only on the search groups.** Against start+CE (all-7 whole):
  - FIX3: −3.6% [−6.6, −0.7].
  - OFF+CE: −1.5% [−4.5, +1.3].
- **hidim and hidimlong still regress in both arms** against start+CE. FIX3 regresses them less.
- **Cost:** FIX3 runs ×1.365 s/gen of OFF (range 1.33–1.40), more than R33's ×1.24.

## Setup
- Production `cma_refine_groups` at 5906f22. jax 0.12.1 CPU in a scratch venv, 4 cores, XLA_PYTHON_CLIENT_MEM_FRACTION 0.1.
- R32/R33 recipe: σ0 .15, adversarial, group_agg None, late_mode min, term_norm z, family_rotation, agent_init per_scenario, adv_scale_invariant, no catch.
- Search scale: B8, K50, 3 scen, pop 16, rotate_every 2, groups base16 / chainlike / manyact / fewact / hidim.
- Start rule: v11exp through apply_artifact_arch, plus KEY_EMA and ITER_READS=1. CONTRAST_DIR and dirscale 4 come from the artifact. memconfig 1024×64, round11 pieces and 8 families, core_subspace_dim 0.
  - I asserted that every pi/key scale piece is constant, so the CMA start point equals the start rule.
- Arms:
  - OFF: `ND_CE_PLAN=0`.
  - FIX3: `ND_CE_PLAN=1 ND_CE_ALPHA=3`.
  - Both use the default train_keys; no ce_alpha leaf was added.
- **5 seeds × 30 gens**, the full design. Total time was about 4.9 h: 3.9 h search and 58 min truth.
  - Per seed I ran OFF then FIX3 back to back, with CRN across arms (same seed).
  - I evaluated the gen-30 centres (`snap["rule"]`).
- **CE record:** present in all 5 FIX3 outputs as `{_ce_plan: True, _ce_alpha0: 3.0, _ce_slots: 64, _ce_theta: 0.9, _ce_h: 0, _ce_sweeps: 20}`, with no ce_alpha leaf. OFF outputs have no `_ce_*` entries.
  - For every FIX3 rule, the truth script asserted that `apply_artifact_arch({"rule": r})` sets CE_PLAN True with α 3, 64 slots, θ .9, 20 sweeps, H 0, then restored state.
- **Truth:**
  - K150, B24, 8 scen per group (one per family), 2 seed sets: 16 units per group, 7 groups.
  - Env sd = 7100000 + 104729·ss + 271·gi; agents sd+31+7s; rngs sd+5.
  - CE pass: `ND_CE_PLAN=1 ND_CE_ALPHA=3`, memory built with ce_extend_memory. 11 rules (start, OFF1–5, FIX1–5) in one lax.map. 2393 s.
  - CE-off pass: start and OFF1–5. 1090 s.
  - CRN across rules within each mode, and across modes.
- Metric: −(.25 soft + .25 hard + .5 modal) regret. Whole-curve is the nanmean over validated points; late-25 is the last 25 steps.
- CIs:
  - "hier" is a crossed bootstrap over seeds and units, groups fixed, 4000 draws.
  - "u" is units only.
  - Per-seed values are listed after ";".

## Absolute whole-curve regret (mean of 16 units; arms are the mean of 5 seeds)
| group | start | start+CE | OFF(off) | OFF+CE | FIX3(CE) |
|---|---|---|---|---|---|
| base16 | .377 | .330 | .346 | .290 | .288 |
| chainlike | .364 | .314 | .334 | .286 | .282 |
| manyact | .456 | .419 | .419 | .384 | .374 |
| fewact | .237 | .195 | .217 | .172 | .172 |
| hidim | .417 | .316 | .487 | .361 | .347 |
| s24a6 | .424 | .397 | .395 | .362 | .361 |
| hidimlong | .435 | .323 | .500 | .404 | .386 |

Start regrets match R33's harness: base16 .377, chainlike .364, hidimlong .435. The two runs link directly.

## PRIMARY: FIX3(CE) − OFF+CE, pp of start-off regret
| unit | whole-curve | late-25 |
|---|---|---|
| base16 | −0.5 [−3.2,+2.3]; +0.2/−2.0/+0.3/−1.9/+0.5 | −2.9 [−10.0,+2.5] |
| chainlike | −1.2 [−3.7,+0.8]; −1.6/−0.7/−0.3/−0.6/−2.9 | **−5.8 [−12.9,−0.9]** |
| manyact | −2.0 [−6.0,+1.1]; −1.4/−3.6/−2.3/−2.2/−0.7 | **−9.7 [−19.1,−1.7]** |
| fewact | −0.2 [−2.3,+2.0] | −5.0 [−12.3,+1.1] |
| hidim | −3.4 [−7.9,+1.7] u[−5.2,−1.7]; +1.6/+1.3/−6.0/−5.0/−8.9 | −4.7 [−12.1,+3.1] |
| s24a6 (held-out) | −0.0 [−2.4,+2.5]; −0.0/−1.6/+2.1/−0.3/−0.4 | −5.3 [−13.9,+1.9] |
| hidimlong (held-out) | −4.3 [−9.4,+0.3] u[−7.1,−1.7]; −1.5/−3.8/−6.1/+0.5/−10.3 | **−7.3 [−15.1,−0.4]** |
| mean of 5 search | **−1.5 [−2.8,−0.1]**; −0.2/−1.1/−2.1/−1.4/−2.7 | **−5.6 [−9.9,−2.0]** |
| held-out 2 | −2.2 [−4.8,+0.5]; −0.8/−2.7/−2.0/+0.1/−5.4 | **−6.3 [−11.9,−0.8]** |
| **all-7** | **−1.7 [−3.1,−0.3] u[−2.6,−0.9]; −0.3/−1.5/−2.0/−1.0/−3.5** | **−5.8 [−10.2,−2.4]; −2.4/−4.0/−5.5/−4.6/−12.6** |

## Link to R33 (all-7, pp of start-off)
| comparison | whole | late-25 |
|---|---|---|
| FIX3(CE) − OFF(off) (R33's main question) | −18.1 [−21.8,−14.5] | −37.7 [−44.5,−30.9] |
| OFF+CE − OFF(off) (bolt-on gain) | −16.4 [−19.9,−13.0] | −31.9 [−38.7,−25.5] |
| start+CE − start (no seed component) | −15.5% [−19.0,−12.1] | −32.3% |

At α3 the bolt-on gain is larger than R33's at α1 (−13.1 whole, −24.3 late), consistent with R31.

## Secondary: does discovery add on top of CE? Δ% vs start+CE
| rule | mean of 5 search | hidim | s24a6 | hidimlong | all-7 |
|---|---|---|---|---|---|
| FIX3(CE), whole | **−7.1 [−10.3,−4.1]** | +9.8 [−5.0,+23.2]; +11.8/+17.8/+9.2/+7.0/+3.2 | **−9.0 [−13.8,−4.6]** | **+19.5 [+7.7,+32.8]** | **−3.6 [−6.6,−0.7]** |
| OFF+CE, whole | **−5.3 [−8.5,−2.6]** | +14.3 [−0.5,+25.8]; +9.7/+16.0/+17.1/+13.6/+15.0 | **−8.9 [−12.7,−5.4]** | **+25.2 [+13.6,+37.5]** | −1.5 [−4.5,+1.3] |
| FIX3(CE), late-25 | −9.3 [−15.5,−3.4] | +5.5 | −5.4 | +30.0 [+6.3,+53.2] | −3.1 [−8.6,+3.0] |
| OFF+CE, late-25 | −1.1 [−7.5,+5.1] | +13.9 | +1.4 | +43.3 [+20.3,+65.1] | **+5.6 [−0.4,+11.5]** |

Late in the curve, the CE-free-discovered rule with CE bolted on is no better than the undiscovered start+CE: +5.6% all-7, +22% held-out. FIX3 keeps its gains late. Most of the co-adaptation effect is late-curve.

## hidim / hidimlong regression
Both arms still regress them against their matched baseline.
- **CE-free discovery vs start, CE off:** hidim +16.7% [+5.5, +29.1], hidimlong +15.0%. This replicates R33's +13.6.
- **Against start+CE:** FIX3 +9.8 / +19.5, OFF+CE +14.3 / +25.2.
- **FIX3 softens the regression** (hidim −3.4 pp, hidimlong −4.3 pp against OFF+CE) but does not remove it.
- **The in-run centre validation shows the same pattern.** Hidim degraded from gen 0 to 29 in 2 of 5 seeds in each arm:
  - OFF: −.149 / −.032 / +.023 / −.143 / −.011.
  - FIX3: −.210 / −.014 / +.011 / −.020 / −.163.
  - Adversarial hidim weight at the last gen: OFF .34, FIX3 .31.

## Proxy trajectory (in-run centre validation, mean of 5 seeds; FIX3 is scored with CE, so compare change within an arm)
| arm | metric | g0 | g4 | g9 | g14 | g19 | g24 | g29 |
|---|---|---|---|---|---|---|---|---|
| OFF | mean of 5 groups | −.403 | −.389 | −.389 | −.384 | −.398 | −.390 | −.394 |
| FIX3 | mean of 5 groups | −.354 | −.354 | −.354 | −.339 | −.335 | −.339 | −.340 |
| OFF | hidim | −.703 | | | | | | −.765 |
| FIX3 | hidim | −.483 | | | | | | −.562 |

- The 4 non-hidim groups improve in both arms. FIX3 improves chainlike and manyact more: Δ +.050 / +.054 vs +.020 / +.048.
- σ at gen 29 is about .122 in both arms.

## Cost (median s/gen over gens ≥ 1, 4-core CPU)
| seed | OFF | FIX3 | ratio |
|---|---|---|---|
| s1 | 38.1 | 51.9 | 1.36 |
| s2 | 38.4 | 50.9 | 1.33 |
| s3 | 38.4 | 52.1 | 1.36 |
| s4 | 37.7 | 51.8 | 1.37 |
| s5 | 38.5 | 53.9 | 1.40 |

- Mean ratio ×1.365.
- 30-gen wall time: OFF about 1165–1200 s, FIX3 about 1545–1665 s.
- Truth K150 per rule: CE about ×1.2.

## Recommendation
**Run production discovery with CE on at fixed α3:** `ND_CE_PLAN=1 ND_CE_ALPHA=3`, with ce_alpha left out of train_keys.
1. Deployment will use CE α3 either way (R31 and R33). Searching with CE gives a rule better matched to it: −1.7 pp whole and −5.8 pp late on all-7, every seed negative. It is the only arm whose discovery gain over start+CE is significant on all-7 (−3.6% vs −1.5%).
2. CE-free discovery plus bolt-on CE has a specific failure: late-curve it does not beat the undiscovered start+CE (+5.6% all-7 late, +22% held-out late).
3. The output rule records CE itself, and apply_artifact_arch picks the record up (verified). Deployment needs no extra flag handling.
4. Do not train ce_alpha (R33 showed it random-walks).
5. **Cost:** +37% per generation. If wall time is binding, the untested question is the equal-wall-time comparison: OFF run for about 1.37× the gens. The co-adaptation margin is small enough that this could change the answer.
6. hidim / hidimlong still need the R27 per-group gate or more hidim scenarios. CE in search does not fix them.

## Caveats
- **The effect is small next to the CIs.**
  - The whole-curve all-7 CI upper bound is −0.3. Per group, only hidim and hidimlong have unit-only CIs that exclude 0; the hier CIs all span 0.
  - Late-25 is noisy (R27 split-half ρ ≈ .19), although its all-7 CI and all 5 seeds agree.
  - The bootstrap holds groups fixed, so it does not generalise to new groups.
- **30 gens versus about 100 in production.** The gap might grow or shrink with more gens.
- I scored centres, not best_rule.
- **Only α = 3 was tested,** and only against bolt-on at α3.
- **The harness is reconstructed** (R33's was lost). Start regrets match R33's within ±.006 on every group I checked, so the two runs are comparable.
- No multiple-comparison correction across 7 groups and 2 metrics. I treat all-7 whole-curve as primary.
- **Hygiene:** no repo changes, nothing committed, git status clean. Nothing was written to checkpoints/ or artifacts/; all output is in ~/exp/R34/res (ephemeral). The compile cache is ~/.jax_compile_cache. All my processes have exited.
- The scratch smoke files search_FIX3_s99 / run_FIX3_s99 are a 2-gen smoke test and are not used.
