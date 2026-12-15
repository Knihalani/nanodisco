# R32 (final): group aggregator A/B at σ0 0.15 (production cma_refine_groups)

## Bottom line
At σ0 = 0.15, no aggregator removes the hidim regression outright: every arm's hidim Δ% CI is above 0, or reaches up to +14.
- **Best: production adversarial weighting (A).**
  - hidim is +5.5% [hier −1.0, +14.2] vs U's +15.9%.
  - Paired A−U on hidim is −10.4 [−17.7, −4.4]; all 3 seeds are negative.
  - Held-out s24a6 is −4.8% [−7.4, −2.6]; A−U is −4.1 [−8.3, −1.2].
  - A is best or near-best on every search group and on hidimlong.
- **softmin τ = 1 (S1) is the only non-adversarial aggregator that helps,** at about half A's effect.
  - S1−U hidim is −5.7 [−8.7, −2.7], held-out −3.0 [−6.9, −0.3].
  - S1's absolute hidim is still +10.2 [+4.2, +18.0].
- **softmin τ = 0.5 (S05) and min (M) are indistinguishable from U.** Every paired CI spans 0.
- **Mechanism contradicts R29's "outvoting" story.**
  - Under U, the selected elites are *above* the population average on hidim, not below.
  - The proxy's per-term reliability is about 0.1–0.3, and hidim's is the lowest.
  - The sharper the aggregator, the more it selects on hidim noise. That is the likely reason min and S05 fail while A's slow, EMA-driven up-weighting of hidim works.

## Setup
Production `cma_refine_groups` (HEAD 1fb9060). jax 0.12.1 CPU, installed in a scratch venv because the container had no jax.
- Start: v11exp + apply_artifact_arch, KEY_EMA / ITER_READS=1 / CONTRAST_DIR; memconfig 1024×64; the round11 pi_scale_pieces / families; core_subspace_dim 0.
- Search groups: base16, chainlike, manyact, fewact, hidim.
- Objective: late_mode=min, term_norm=z, family_rotation, agent_init=per_scenario, adv_scale_invariant, no catch.
- Search: σ0 .15, B8, K50, scen 3, pop 16, rotate_every 2, **15 gens**, seeds 1/2/3 (CRN across arms). diag=True and a trace; diag is trajectory-neutral here.
- Truth: K150, B24, 8 scen/group (all 8 families), 2 fresh seed sets → 16 units/group. 7 groups: the 5 search groups, held-out s24a6 (24 states, 6 actions, H24) and hidimlong. 16 rules (start + 15 gen-15 centres) in one lax.map, CRN.
- Metric: −(0.25 soft + 0.25 hard + 0.5 modal) regret, whole-curve nanmean and late-25.
- Δ% = (rule − start)/start (negative = better). hierCI = bootstrap over seeds × units; u = units only.

Start regret (whole-curve): base16 .448, chainlike .424, manyact .542, fewact .307, hidim .501, s24a6 .506, hidimlong .503.

## Per-arm Δ% vs start, whole-curve mean — pt [hierCI], seeds s1/s2/s3

| arm | hidim | held-out s24a6 | mean of 5 search | mean of 6 | hidimlong |
|---|---|---|---|---|---|
| U | +15.9 [+8.0,+24.9]; +12.9/+16.3/+18.4 | −0.7 [−4.4,+2.9]; −2.5/−1.7/+2.1 | +0.7 [−2.0,+3.8] | +0.4 [−1.8,+2.7] | +17.7 [+7.9,+27.4] |
| **A** | **+5.5 [−1.0,+14.2]; −1.2/+12.0/+5.7** | **−4.8 [−7.4,−2.6]; −4.1/−5.2/−5.1** | **−3.4 [−5.6,−1.3]** | **−3.6 [−5.7,−1.9]** | +11.3 [+4.4,+19.2] |
| S1 | +10.2 [+4.2,+18.0]; +8.4/+10.7/+11.5 | −3.7 [−6.4,−0.9]; −4.2/−2.7/−4.2 | −1.6 [−3.6,+0.6] | −2.0 [−4.2,+0.1] | +13.8 [+6.8,+21.3] |
| S05 | +15.2 [+6.5,+24.4]; +16.1/+15.4/+14.3 | −2.3 [−4.5,−0.1] | −0.2 [−2.9,+2.6] | −0.6 [−3.1,+2.0] | +15.8 [+8.2,+24.3] |
| M | +13.4 [+4.3,+22.6]; +13.6/+9.9/+16.8 | −1.8 [−4.1,+0.5] | +0.0 [−2.0,+1.9] | −0.3 [−2.0,+1.5] | +15.7 [+7.6,+23.8] |

Per search group:
- A: base16 −6.3, chainlike −7.4, manyact −5.3, fewact −3.3 (the first three have CIs that exclude 0).
- S1: −5.0, −5.6, −5.2, −2.6.
- U: −3.6, −2.7, −2.1, −4.1.

### Late-25 regret
| arm | hidim | s24a6 | mean of 6 |
|---|---|---|---|
| U | +27.7 [+11.9,+52.9] | +1.5 | +4.0 |
| A | +7.4 [−5.0,+23.1] | −4.6 [−8.8,−0.8] | −3.5 [−7.5,+0.2] |
| S1 | +13.7 [+3.6,+31.0] | −3.1 | −1.0 |
| S05 | +25.2 | −0.7 | +2.3 |
| M | +21.9 | −0.3 | +2.5 |

## Paired vs U (same seed): Δ of Δ%, [hierCI] u[unitCI], per seed

| comparison | hidim (mean) | s24a6 (mean) | mean of 6 (mean) | hidim (late) | s24a6 (late) |
|---|---|---|---|---|---|
| **A−U** | **−10.4 [−17.7,−4.4]** u[−15.0,−6.1]; −14.1/−4.3/−12.7 | **−4.1 [−8.3,−1.2]**; −1.6/−3.4/−7.2 | **−4.0 [−7.2,−1.6]** | −20.3 [−38.0,−7.9] | −6.2 [−13.1,−1.1] |
| S1−U | −5.7 [−8.7,−2.7]; −4.5/−5.7/−6.9 | −3.0 [−6.9,−0.3]; −1.7/−0.9/−6.3 | −2.4 [−4.7,−0.7] | −14.0 [−24.8,−5.0] | −4.6 [−11.1,+0.5] |
| S05−U | −0.6 [−4.7,+4.1]; +3.2/−1.0/−4.2 | −1.5 [−5.1,+2.1] | −1.0 [−4.1,+1.3] | −2.4 (spans 0) | −2.3 (spans 0) |
| M−U | −2.5 [−7.3,+2.5]; +0.7/−6.4/−1.7 | −1.0 [−3.2,+1.9] | −0.7 [−2.6,+1.6] | −5.7 (spans 0) | −1.8 (spans 0) |

hidimlong: A−U −6.4 [−11.5,−1.9]; S1−U −3.9 [−9.5,−0.3].

## Decision rule
| arm | hidim CI upper ≤ 0? | clearly better than U on hidim? | held-out not worse than U? | verdict |
|---|---|---|---|---|
| A | no (+14.2) | yes | yes (better) | **ACCEPT** (strongest) |
| S1 | no | yes | yes (better) | **ACCEPT** (weaker) |
| S05 | no | no | yes | REJECT |
| M | no | no | yes | REJECT |

## Mechanism diagnostic (search logs, log/diag/trace)
**Elite hidim z.** Mean z of the top-μ by aggregated fitness, on the per-group train-batch z, averaged over gens and seeds:

| arm | hidim elite z | fraction of gens with hidim elite z < 0 |
|---|---|---|
| U | +0.35 | 0.22 |
| A | +0.48 | 0.13 |
| S1 | +0.34 | 0.22 |
| S05 | +0.37 | 0.16 |
| M | +0.41 | 0.13 |

Even under U, selection is not picking hidim-degrading candidates on the training batch. The aggregators raise the worst-group z of the elites (U −0.53, S1 −0.39, S05 −0.29, M −0.27; A −0.62), which is what they are meant to do. That still does not transfer.

**Centre validation hidim, gen0 → gen15** (in-run fixed val set; higher = better):

| arm | s1 / s2 / s3 |
|---|---|
| U | −.070 / −.015 / −.224 |
| **A** | **+.007 / +.017 / +.046** (only arm positive in all 3) |
| S1 | −.044 / −.088 / −.067 |
| S05 | −.113 / −.109 / −.054 |
| M | −.118 / +.014 / −.123 |

The other 4 groups improve on val in every arm.

**A's adversarial weights** start uniform at 0.2 and by gen 15 put hidim at 0.30 / 0.29 / 0.36, the highest of the 5 groups.

**Proxy reliability** (diag median ρ_t, ANOVA): roughly 0.0–0.4 per term, with hidim the lowest (−0.2 to 0.22).

**Interpretation.** At B8/K50/3 scen, hidim's per-generation ranking signal is nearly noise. Per-candidate non-compensatory aggregation (min, sharp softmin) amplifies exactly that noise. Adversarial weighting instead raises hidim's weight persistently, using the centre's validation performance, so its small true signal accumulates over generations.

## Recommendation
1. Pair σ0 = 0.15 with **`adversarial=True` and `group_agg=None`** (production adversarial weighting). Adversarial weighting is still needed; in this test it is the hidim protection.
2. Do not use `min` or `softmin τ = 0.5`.
3. softmin τ = 1 is a valid but weaker alternative. Next test: **A + softmin τ = 1** (adversarial weights as w_g inside softmin, untested here), and/or A with a larger adv_eta. Pair with the R27 per-group gate on hidim, since even A's hidim CI does not exclude a regression (upper bound +14, seed s2 +12.0) and hidimlong still regresses +11%.
4. Consider more hidim scenarios per gen (more replicates for the least reliable term) rather than a sharper aggregator.

## Caveats
- **3 search seeds, 15 gens.** n = 3 seed CIs are coarse. Production runs ~100 gens.
- **U does not reproduce R29's held-out gain.** At 15 gens, U's held-out s24a6 is −0.7% [−4.4, +2.9], vs R29's −6.6% at 10 gens. hidim is +15.9 here vs +9.0 there. Differences that could explain this:
  - production `cma_refine_groups` (its val/agent seeding, the term_norm objective, μ weights) vs R29's own loop;
  - 15 vs 10 gens (more drift);
  - a different truth env/agent seeding scheme (start regrets differ: s24a6 .506 here vs .424 in R29).
  
  The paired-vs-U comparisons are internally consistent; the absolute levels are not comparable to R29.
- Late-25 is noisy (R27 split-half ρ ≈ 0.19); I rely on whole-curve.
- hidimlong was never searched and regresses in every arm (+11 to +18%). Concentrated-obs groups remain the weak spot.
- diag's "rho" for the aggregated index assumes a linear weighted mean, so it is not meaningful for the softmin/min arms; I used only the per-term ρ_t.
- CPU JAX 0.12.1. No repo files modified, nothing committed. Nothing was written to checkpoints/ or artifacts/; all out_paths are in ~/exp/R32/res. All processes I started have exited. ~/exp is ephemeral container storage.

## Scripts (~/exp/R32)
- `search.py ARM SEED ITERS` calls production cma_refine_groups with the arm kwargs, trace and diag.
  - Output: `res/search_{arm}_s{seed}.pkl` (rule, mean, trace, term_fits, fits, w).
  - Also `res/run_*.pkl` (snapshot with cma_state) and `.diag.npz`.
  - `queue.sh SEED ITERS` runs the arms in sequence.
- `truth.py OUT GROUPS SSETS rules...` (K150 B24 8scen; env seed 7100000+104729·ss+271·gi; agents sd+31+7s; rngs sd+5) → `res/truth_{a,b,c}.pkl`.
- `analyze.py truth_*.pkl` → `res/analysis.txt` (all tables, both metrics).
- `mech.py` prints the selection-differential, centre-val and advw diagnostics.
- Logs: `res/log_{arm}_s{seed}.txt`.
