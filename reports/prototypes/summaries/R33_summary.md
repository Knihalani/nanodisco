# R33 (final): discovery with CE planning on vs off (production cma_refine_groups, R32 recipe)

Session session_01YBqaybrR6yqcQRFsN9Dk7x; report received 2026-12-15 08:25 UTC. Verbatim below the marker line.


## Bottom line
- **Main question:** ON (discovery with CE, ce_alpha trained), deployed with CE on, beats OFF deployed with CE off by a wide margin.
  - all-7 whole-curve: −14.3 pp of start regret [hier −17.0, −11.3]. Every group and every seed is negative.
  - late-25: −28.6 pp [−33.1, −23.8].
  - hidim: −19.3 [−31.0, −8.3]. Held-out s24a6: −8.8 [−13.9, −3.5]. hidimlong: −14.5 [−25.6, −4.5].
- **Most of that gain is the CE planner itself, not co-adaptation.**
  - Switching CE on for the OFF rule after the fact gives −13.1 pp [−15.5, −10.5] all-7.
  - ON vs OFF+CE is only −1.2 pp [−2.9, +1.0] whole-curve and −4.4 [−8.0, +0.1] late-25. The direction favours ON, but the CI touches 0. The only group whose CI excludes 0 is chainlike (−2.8 whole, −5.1 late).
- **Discovery does add on top of CE.** ON vs the untrained start with CE on:
  - mean of the 5 search groups: −6.5% [−10.5, −1.9];
  - s24a6: −9.0% [−11.9, −5.7].
  - But hidim (+12.7% [−4.3, +33.7]) and hidimlong (+18.6% [+4.4, +31.4]) still regress against that CE-on baseline. All-7: −3.2% [−6.9, +0.9].
- **Trained ce_alpha gives no consistent signal.** It wanders seed to seed (final values 1.15 / 0.61 / 1.20) and looks like a random walk at σ ≈ 0.14.
- **CE-trained rules depend on CE.** Deployed with CE off, ON rules are worse than OFF rules by +3.6 pp [+2.1, +5.3] all-7.
- **Cost:** ×1.24 CMA s/gen.
- **ONfix (fixed α) was not run.** I stopped it to avoid roughly 1.7 h more.

## Setup
- Production `cma_refine_groups` at c3acb1e, jax 0.12.1 CPU (scratch venv, 4 cores).
- Search recipe (R32): σ0 0.15, adversarial, group_agg None, late_mode min, term_norm z, family_rotation, agent_init per_scenario, adv_scale_invariant, no catch.
- Search scale: B8, K50, 3 scen, pop 16, rotate_every 2, 15 gens, seeds 1/2/3. Same seeds in both arms, so env/agent CRN.
- Start rule: v11exp, `apply_artifact_arch`, KEY_EMA, ITER_READS=1, CONTRAST_DIR.
  - memconfig 1024×64, round11 pi_scale_pieces and 8 families, core_subspace_dim 0.
  - Search groups: base16, chainlike, manyact, fewact, hidim.
  - I checked that the v11exp scale pieces are constant, so CMA's starting point equals the raw start rule.
- Arms:
  - OFF: `ND_CE_PLAN=0`.
  - ON: `ND_CE_PLAN=1 ND_CE_ALPHA=1`, train_keys = HEAD_KEYS + ("ce_alpha",).
- Truth protocol:
  - K150, B24, 8 scenarios per group (one per family), 2 seed sets, so 16 units per group, 7 groups.
  - 7 rules (start, OFF1–3, ON1–3) in one lax.map, run in two processes: `ND_CE_PLAN=0` and `ND_CE_PLAN=1`, with `ce_extend_memory` per scenario.
  - α = the rule's own `ce_alpha`, else 1.
  - Identical env, agent and rng seeds in both modes, so CRN across rules and modes.
- Metric: −(0.25 soft + 0.25 hard + 0.5 modal) regret, whole-curve nanmean and late-25.
- CIs: hier = bootstrap over seeds × units; u = units only. Start-only rows have no seed component.

## Absolute whole-curve regret
| group | start | start+CE |
|---|---|---|
| base16 | .377 | .323 |
| chainlike | .364 | .316 |
| manyact | .492 | .454 |
| fewact | .201 | .172 |
| hidim | .411 | .344 |
| s24a6 | .447 | .413 |
| hidimlong | .435 | .356 |

So start+CE is −13.1% [−15.2, −10.5] all-7 whole-curve and −25.0% late-25. Every group's CI excludes 0.

## Δ% vs start (CE off), whole-curve: pt [hierCI]; seeds s1/s2/s3
| rule / deploy | hidim | s24a6 | hidimlong | mean of 5 search | all-7 |
|---|---|---|---|---|---|
| OFF / off | +13.6 [+4.4,+23.7]; +10.7/+16.8/+13.3 | −7.1 [−9.5,−5.1] | +11.7 [+2.1,+23.8] | −3.5 [−5.7,−1.3] | −1.9 [−3.8,+0.2] |
| OFF / CE | −5.5 [−12.6,+2.9] | −14.7 [−19.1,−10.8] | +0.3 [−9.1,+10.4] | −18.1 [−20.7,−15.1] | −15.0 [−17.3,−12.2] |
| ON / off | +15.8 [+5.9,+26.2] | −2.8 [−5.9,+1.0] | +15.1 [+4.8,+27.0] | +0.0 [−3.1,+3.4] | +1.8 [−0.7,+4.3] |
| **ON / CE** | −5.7 [−18.1,+8.7]; −1.3/−0.6/−15.2 | **−15.9 [−20.3,−11.7]** | −2.8 [−14.3,+9.1] | **−18.9 [−22.1,−15.1]** | **−16.2 [−19.2,−12.7]**; −15.4/−14.7/−18.4 |

The other search groups for ON/CE: base16 −23.5, chainlike −22.6, manyact −15.8, fewact −26.8. All CIs exclude 0.

## Paired comparisons (pp of start-off regret), whole-curve [hierCI]; late-25 in the last column
| comparison | base16 | chainlike | manyact | fewact | hidim | s24a6 | hidimlong | all-7 | all-7 late-25 |
|---|---|---|---|---|---|---|---|---|---|
| **MAIN: ON(CE) − OFF(off)** | −15.1 | −14.4 | −9.0 | −19.1 | −19.3 [−31.0,−8.3]; −12.0/−17.4/−28.5 | −8.8 [−13.9,−3.5]; −10.0/−6.0/−10.4 | −14.5 [−25.6,−4.5] | **−14.3 [−17.0,−11.3]; −13.0/−13.3/−16.5** | −28.6 [−33.1,−23.8] |
| OFF+CE − OFF (does CE help a CE-free rule?) | −14.2 | −11.6 | −9.1 | −18.8 | −19.0 | −7.6 | −11.4 | −13.1 [−15.5,−10.5] | −24.3 [−28.6,−19.7] |
| ON(CE) − OFF+CE (co-adapt vs bolt-on) | −0.8 | **−2.8 [−5.3,−0.1]** | +0.1 | −0.4 | −0.2 [−9.4,+11.9]; +4.8/+3.0/−8.6 | −1.2 [−3.7,+1.8] | −3.1 [−9.6,+2.6] | −1.2 [−2.9,+1.0]; −1.6/+0.2/−2.3 | −4.4 [−8.0,+0.1]; u[−7.0,−1.6] |
| ON(off) − OFF(off) (CE dependence) | +4.3 | +3.4 | +5.4 | +2.4 | +2.2 | +4.3 | +3.4 | +3.6 [+2.1,+5.3] | +4.5 [+1.3,+7.7] |

## Does discovery add on top of CE? Δ% vs start+CE, whole-curve
| rule | mean of 5 search | hidim | s24a6 | hidimlong | all-7 |
|---|---|---|---|---|---|
| ON / CE | −6.5 [−10.5,−1.9] | +12.7 [−4.3,+33.7]; +18.0/+18.8/+1.4 | −9.0 [−11.9,−5.7] | +18.6 [+4.4,+31.4] | −3.2 [−6.9,+0.9] |
| OFF / CE | −5.5 [−8.3,−2.8] | +13.0 [+3.7,+25.2] | −7.7 [−9.8,−5.8] | +22.3 [+9.7,+35.2] | −1.8 [−4.6,+1.0] |

Late-25 is similar. ON/CE: search −8.0, hidim +5.1, s24a6 −5.9, hidimlong +17.5, all-7 −4.1 [−10.9, +4.8].

## Does hidim still regress?
- **Against each arm's own baseline, yes, in both arms.**
  - OFF/off vs start: +13.6%. This replicates R32's direction, though larger than R32 arm A's +5.5.
  - ON/CE vs start+CE: +12.7%.
  - hidimlong regresses in both: +11.7 and +18.6.
- **Against start-off, ON/CE is −5.7%,** because the CE gain (−16%) masks the discovery regression.
- **Seed 3 is the exception:** hidim +1.4% vs start+CE, while s1/s2 are about +18. Its final α = 1.20, but n = 3 cannot attribute this to α.

## ce_alpha trajectory (centre, gens 0–14, α0 = 1)
| seed | trajectory | final |
|---|---|---|
| s1 | .92 .92 .96 .96 .91 .91 .91 .87 .90 .89 .90 .92 .99 1.04 1.15 | 1.15 |
| s2 | 1.13 1.18 1.08 1.00 1.04 1.10 .94 .78 .97 1.08 .92 .73 .66 .52 .61 | 0.61 |
| s3 | 1.06 1.02 .89 .73 .87 .95 1.03 1.08 1.11 1.03 1.21 1.21 1.32 1.27 1.20 | 1.20 |

There is no common direction. Steps are about 0.1/gen, consistent with σ-driven drift under a noisy proxy. Note the R30 standalone optimum was α ≈ 3, which is far from where CMA wanders.

## Cost (median s/gen after gen 0, 4-core CPU)
| arm | s/gen by seed | 15-gen wall time |
|---|---|---|
| OFF | 44.8 / 46.7 | ≈700 s |
| ON | 57.4 / 57.9 / 56.1 | 860–970 s |

- ×1.24 per generation.
- Gen 0 including compile: 76 s for ON vs 65 s for OFF (ON s1's 164 s overlapped my truth smoke test).
- Truth K150 per mode: 1363 s CE-off vs 1619 s CE-on (×1.19).

## Recommendation
1. **Deploy with `ND_CE_PLAN=1`: yes, strongly.** CE on the start rule gives −13% all-7 whole-curve and −25% late-25, and on a discovered rule −13 pp. It helps every group, including held-out s24a6 and hidimlong.
2. **Production discovery with `ND_CE_PLAN=1`: a qualified yes.** Against bolting CE on afterwards, the advantage is small and not yet significant (−1.2 pp whole, −4.4 late, CI touching 0) and costs +24% per gen.
   - The rule then depends on CE (+3.6 pp worse if deployed without it), so artifacts must carry the flag.
   - The §25 open item, `apply_artifact_arch` turning CE on for rules with `ce_alpha`, should be done first.
   - If wall time is binding, CE-off discovery plus CE-on deployment captures about 90% of the gain.
3. **Do not train `ce_alpha` in its current parametrisation.** It random-walks around 1 and gives no signal at this scale. Either:
   - fix α (the ONfix arm, not run; worth a cheap follow-up), possibly at a larger value given R30's α=3 result; or
   - parametrise it as log α with its own step size.
4. **CE does not fix the hidim/hidimlong discovery regression.** Discovery still regresses them by +13–19% relative to the matching baseline. The R27 per-group gate (or more hidim scenarios per generation) is still needed.

## Caveats
- **Scale.** 3 seeds and 15 gens (production runs about 100). Seed-level CIs are coarse, and ON(CE) − OFF+CE in particular is underpowered.
- **ONfix not run.** I killed it after it started (s1, no results), so I cannot separate "CE during search" from "α trained".
- **Reconstructed harness, so absolute regrets are not comparable to R32.** The R32 scripts were not in this container (~/exp is ephemeral), so I rewrote search/truth/analysis following the R32 summary. The truth seeding follows the summary formula, but start regrets differ from R32's (base16 .377 vs .448, s24a6 .447 vs .506), so the scheme likely differs in detail. All comparisons here are internally CRN-paired.
- **Late-25 is noisy** (R27 split-half ρ ≈ 0.19). I treat whole-curve as primary.
- **Start-only CIs** (start+CE vs start) have no seed component.

## Hygiene
No repo files modified, nothing committed, git status clean. Nothing was written to checkpoints/ or artifacts/. All my processes are killed.

## Scripts and results (~/exp/R33, ephemeral container storage)
- `search.py ARM SEED ITERS` (ARM = OFF / ON / ONfix): production `cma_refine_groups` with the R32 recipe and a trace.
  - Output: `res/search_{arm}_s{seed}.pkl` (rule, best_rule, hist, gen_t, alpha_traj, adversarial weights, center_fg) and `res/run_*.pkl` snapshots.
- `queue.sh` / `queue2.sh`: run order.
- `truth.py OUT GROUPS SSETS name=path...`: K150, B24, 8 scen.
  - Env seed: sd = 7100000 + 104729·ss + 271·gi. Agents: sd + 31 + 7s. rngs: sd + 5.
  - Output: `res/truth_off.pkl`, `res/truth_on.pkl` (curves (R, scen, K) per (group, sset)).
- `analyze.py truth_off.pkl truth_on.pkl` writes `res/analysis.txt` (every table above, both metrics).
- Logs: `res/log_{arm}_s{seed}.txt`, `res/log_truth_{off,on}.txt`.
