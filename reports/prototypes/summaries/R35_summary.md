# R35 summary: CE grouping quality vs capacity (oracle / exact / recenter descriptors, 64-256 slots)

*Saved verbatim from the R35 session's report (2026-12-15). Patch and scripts: `reports/prototypes/R35/`.*

## Bottom line
- **At CE-64's slot budget, better grouping gains nothing.** Oracle-64 (exact env-observation id) vs CE-64: **+0.02 z [−0.24, +0.25]**, 5/3/3 envs.
- **The headroom needs more capacity.** Oracle-256 vs CE-64: **+0.29 z [−0.07, +0.68]**; Breakout +1.43, FourRooms +1.09 and MemoryChain +0.60 have CI > 0. It costs ×1.75–2.1 wall time. CE-256 (key grouping at 256 slots) is **−0.12** vs CE-64: Catch and Breakout gain, SpaceInvaders and Seaquest lose (CI < 0).
- **No cheap variant recovers a significant share of that +0.29 at ≤ CE-64 wall time:**

| Variant | z vs CE-64 | Pure-compute cost vs CE-64 |
|---|---|---|
| exact-64 | +0.03 [−0.11, +0.16] | ×1.085 (over budget) |
| recenter-64 | −0.03 [−0.17, +0.11] | ×1.01 (≈ budget) |
| exact-96 with 10 sweeps | +0.06 [−0.20, +0.31] (best point estimate; FourRooms and MemoryChain CI > 0, Asterix CI < 0) | ×1.07 |

- **Recommendation:** keep CE-64 as the default. No grouping variant meets the speed requirement with a gain.

## Setup
- Artifact v2 only. **v11exp was not run (no time).**
- `suite.run_bench_seeds`, exact path, final_bench defaults (inner_steps 400, B32, H20, KEY_EMA, ITER_READS=1), 16 paired seeds (0–15), α = 3.
- 11 envs: Breakout, Asterix, Freeway, Seaquest, SpaceInvaders, Catch, DeepSea (8×8 grid), DiscountingChain, SimpleBandit, FourRooms, MemoryChain. UmbrellaChain is excluded: its obs is a 3-vector, not a grid.
- z as in R31: paired mean diff / pooled seed SD, winsorised at ±3, bootstrap CI over envs.
- CPU, 4 cores, 2 cells in parallel; 88 cells, about 3.4 h.

**Arms**
- off; CE-64; CE-256.
- **Oracle-64 / Oracle-256:** exact-match leader clustering on a fixed 64-d Gaussian projection of the raw gymnax observation with the wrapper's phase clock removed. A new slot opens iff ‖x−c‖² > 1e-4(1+‖x‖²); when full, the step joins the nearest centroid. No EMA centring.
- **exact-64:** the same exact-match assignment on the agent's *own* frozen key pre-activation key_obs(obs) with the phase column zeroed (32-d). It is injective in practice and needs no env access beyond the agent features.
- **recenter-64:** R30 key, but centroids are stored uncentred and re-centred with the current EMA mean each step, removing EMA-drift splits.
- **exact-96 with 10 sweeps:** exact descriptor, 96 slots, 10 VI sweeps, an attempt to buy capacity at constant cost.

## Aggregate: mean z [95% CI over envs]
| Arm | vs off | vs CE-64 |
|---|---|---|
| CE-64 | +0.71 [+0.27, +1.20] | — |
| exact-64 | +0.73 [+0.31, +1.22] | +0.03 [−0.11, +0.16] |
| Oracle-64 | +0.71 [+0.34, +1.09] | +0.02 [−0.24, +0.25] |
| recenter-64 | +0.69 [+0.22, +1.23] | −0.03 [−0.17, +0.11] |
| exact-96, 10 sweeps | +0.87 [+0.35, +1.46] | +0.06 [−0.20, +0.31] |
| CE-256 | +0.63 [+0.18, +1.19] | −0.12 [−0.54, +0.29] |
| Oracle-256 | **+1.01 [+0.53, +1.57]** | **+0.29 [−0.07, +0.68]** |

CE-64 vs off reproduces R31: 9 envs up, 2 down; Asterix, SpaceInvaders, DeepSea, FourRooms and MemoryChain have CI > 0.

## Per-env z vs CE-64
`+` = per-env bootstrap CI > 0; `-` = CI < 0.

| env | exact-64 | Oracle-64 | recenter-64 | exact-96/10 | CE-256 | Oracle-256 |
|---|---|---|---|---|---|---|
| Breakout | +0.31 | +0.01 | −0.28 | −0.17 | +0.62+ | +1.43+ |
| Asterix | −0.13 | −0.59- | −0.15 | −0.73- | −0.30 | −0.24 |
| Freeway | −0.01 | +0.28 | +0.18 | +0.05 | −0.20 | +0.09 |
| Seaquest | +0.10 | +0.34 | −0.22 | −0.29 | −1.34- | −0.41 |
| SpaceInvaders | −0.50 | −0.82- | −0.40- | −0.34 | −1.29- | −0.60- |
| Catch | +0.11 | −0.17 | +0.18 | +0.45 | +1.07+ | +1.07+ |
| DeepSea | 0.00 | 0.00 | 0.00 | −0.19 | −0.15- | −0.11- |
| DiscountingChain | −0.13 | +0.45 | −0.18 | +0.53 | +0.54 | +0.25 |
| SimpleBandit | 0 | 0 | 0 | 0 | 0 | 0 |
| FourRooms | +0.48+ | +0.62+ | +0.48 | +0.62+ | −0.08 | +1.09+ |
| MemoryChain | +0.07 | +0.07 | +0.03 | +0.68+ | −0.24 | +0.60+ |

## Per-env z vs off
| env | CE-64 | exact-64 | Oracle-64 | recenter-64 | exact-96/10 | CE-256 | Oracle-256 |
|---|---|---|---|---|---|---|---|
| Breakout | −0.26 | −0.04 | −0.26 | −0.48 | −0.40 | +0.25 | +0.91+ |
| Asterix | +2.58+ | +2.39+ | +1.95+ | +2.75+ | +2.22+ | +2.68+ | +2.29+ |
| Freeway | +0.21 | +0.19 | +0.51+ | +0.41+ | +0.25 | +0.01 | +0.31 |
| Seaquest | +0.53 | +0.62 | +0.72+ | +0.34 | +0.28 | −0.33 | +0.15 |
| SpaceInvaders | +1.02+ | +0.43+ | +0.14 | +0.60+ | +0.68+ | −0.24 | +0.38 |
| Catch | +0.69 | +0.75+ | +0.47+ | +0.83+ | +1.05+ | +1.43+ | +1.43+ |
| DeepSea | +0.95+ | +0.95+ | +0.95+ | +0.95+ | +0.78+ | +0.84+ | +0.89+ |
| DiscountingChain | −0.27 | −0.40 | +0.19 | −0.44 | +0.27 | +0.30 | 0.00 |
| SimpleBandit | +0.25 | +0.25 | +0.25 | +0.25 | +0.25 | +0.25 | +0.25 |
| FourRooms | +0.62+ | +1.10+ | +1.07+ | +0.95+ | +1.14+ | +0.61+ | +1.51+ |
| MemoryChain | +1.44+ | +1.80+ | +1.80+ | +1.43+ | +3.00+ | +1.18+ | +2.94+ |

Raw-unit tables with diffs, CIs, up/down/tie counts and per-cell compile/exec are in `/tmp/claude-0/s/669735458561/scratchpad/r35/table_vs_off.txt` and `table_vs_ce64.txt`.

## Diagnostics (v2, 2 seeds, final memory, mean over 32 lanes)
- **merge** = fraction of distinct observations whose first visit went to a slot already holding another observation.
- **split** = fraction of distinct observations that appear in more than one slot.
- **blocked** = fraction of all steps where a new slot should open but the lane is full.
- Exact-64 was run on 3 envs only: Breakout 64 / 43.4 / 437 / 0.85 / 0.00 / 0.52; FourRooms 61 / 27.0 / 83 / 0.22 / 0.00 / 0.17; MemoryChain 6 / 6.0 / 6 / 0.00 / 0.00 / 0.00. These are oracle-like.

| env | arm | used | eff (exp of entropy) | distinct obs per lane | merge | split | blocked |
|---|---|---|---|---|---|---|---|
| Breakout | CE-64 / Oracle-64 / recenter-64 | 64/64/64 | 34.7/42.9/38.6 | 332/447/333 | .85/.86/.84 | .28/.00/.19 | .96/.53/.53 |
| Asterix | CE / Oracle | 64/64 | 56.8/21.8 | 4718/4646 | .99/.99 | .01/0 | .91/.91 |
| Freeway | CE / Oracle | 64/64 | 57.2/42.2 | 5149/5121 | .99/.99 | .01/0 | .93/.96 |
| Seaquest | CE / Oracle | 64/64 | 48.9/27.9 | 4668/4030 | .99/.98 | .02/0 | .98/.81 |
| SpaceInvaders | CE / Oracle | 64/64 | 30.4/23.5 | 4734/4847 | .99/.99 | .04/0 | .90/.90 |
| Catch | CE / Oracle / recenter | 64/64/64 | 49.1/41.5/48.8 | 194 | .67/.67/.67 | .26/.01/.12 | .63/.60/.61 |
| DeepSea | all | 35 | 16.0 | 35 | 0 | 0 | 0 |
| DiscountingChain | CE / Oracle | 64/64 | 2.5/1.2 | 7927 (obs carries a time counter) | .99 | 0 | .79/.98 |
| SimpleBandit | CE / Oracle | 64/1 | 1.1/1.0 | 1 | 0 | **1.00**/0 | .88/0 |
| FourRooms | CE / Oracle / recenter | 56/63/54 | 15.3/33.9/19.0 | 62/76/69 | **.90**/.15/.90 | .72/0/.65 | .01/.05/.02 |
| MemoryChain | CE / Oracle / recenter | 10/6/3 | 5.2/6.0/2.4 | 6 | **.50**/0/.50 | 1.0/0/0 | 0 |

Other arms tried on diagnostics only:
- Phase-free key with cosine (nph64) did not fix FourRooms or MemoryChain merges.
- θ = 0.99 is harmful: MemoryChain fills all 64 slots with junk splits (final 0.000 vs 0.086), and FourRooms still merges 65%.

**Reading.**
1. *Pixel envs:* every descriptor merges 98–99% of distinct observations, the oracle included. A lane sees about 4.5–5k distinct frames against 64 slots. Grouping quality cannot matter there at this capacity; which centroids get kept matters more. Oracle-64 is worse than the key on SpaceInvaders and Asterix (CI < 0): when the lane is full, nearest-in-key generalises better than nearest-in-pixels.
2. *Catch:* 194 distinct observations, 67% merged under every descriptor, so the limit is capacity. Every ≥ 128-slot arm reaches the 0.11 return ceiling.
3. *R30 key failure modes (real):* the key merges distinct low-dimensional states (FourRooms 90%, MemoryChain 50% — R30's "fatal merge") and spreads a single observation over 64 junk slots (SimpleBandit). Exact/oracle remove both. The payoff is only FourRooms (+0.5 to +0.6, CI > 0); MemoryChain gains only when combined with more slots (exact-96, Oracle-256).
4. *Splits from EMA drift:* the R30 key splits 26–28% of observations on Catch and Breakout. Recentering halves that, with no z effect.

## Cost table
**Main run** (16 seeds per cell, 2 cells in parallel, summed over 11 envs; compile s / exec s):

| | off | CE-64 | exact-64 | Oracle-64 | recenter-64 | exact-96/10 | CE-256 | Oracle-256 |
|---|---|---|---|---|---|---|---|---|
| total | 106/2125 | 94/2308 | 94/2310 | 103/2408 | 90/2210 | 96/2367 | 100/4596 | 95/4033 |
| exec vs CE-64 | ×0.92 | ×1.00 | ×1.00 | ×1.04 | ×0.96 | ×1.03 | ×1.99 | ×1.75 |

Per-env compile/exec, CE-64 then CE-256:
- Seaquest 14/801 → 13/1134
- Asterix 16/185 → 16/471
- SpaceInvaders 8/161 → 8/357
- Breakout 7/119 → 7/263
- Catch 6/108 → 7/265
- SimpleBandit 7/281 → 8/681
- the rest 4–7/83–163 → 6–7/183–386

Compile time is flat across arms (4–22 s per env).

**Clean sequential timing** (4 seeds, 2 repeats, nothing else running). Exec s summed over Catch, Breakout, Asterix, FourRooms; α = 3, so trajectories differ:
- off 83.8; CE-64 91.9; exact-64 100.4 (×1.09); recenter-64 96.5 (×1.05); exact-96/10 104.0 (×1.13); CE-256 200.6 (×2.18).

**Pure compute** (`ND_CE_ALPHA=0`, so the planner runs fully but trajectories are bitwise identical to off; Asterix + Catch, 2 repeats). This is the fair cost measure:

| | off | CE-64 | exact-64 | recenter-64 | exact-96/10 | Oracle-64 | CE-256 |
|---|---|---|---|---|---|---|---|
| exec vs CE-64 | ×0.914 | ×1.000 | ×1.085 | ×1.009 | ×1.068 | ×1.049 | ×2.116 |
| CE overhead over off | — | +3.8 s | +7.7 s | +4.2 s | +6.9 s | +6.1 s | +54 s |

Repeat noise is about ±2 s per cell.

Where CE-256's cost goes: in an in-jit micro-benchmark of `_ce_plan` (B32, T20, A3), CE-64 takes 3.5 ms/step and CE-256 17 ms/step; with 1 VI sweep, CE-256 drops to 7.5 ms/step. So value iteration over the dense (C,A,C) model dominates. A sparse top-4-successor model saved little (14.9 ms), and a row-scatter leader update did not help (XLA:CPU scatter in a scan is slower than the select). Capacity is therefore not cheap in this formulation.

## Recommendation
1. **Keep CE-64 (key, θ 0.9) as the default.** At equal capacity the oracle leaves +0.02 z, and no cheap variant beats CE-64 significantly at ≤ CE-64 cost:
   - exact-64: +0.03 at ×1.085.
   - recenter-64: −0.03 at ×1.01.
2. **The remaining headroom is about +0.3 z (Oracle-256) and needs capacity.** The next experiment that could pay off: exact descriptor at 128–256 slots, with VI cost cut by warm-starting V across inner steps (store V in memory, 2–5 sweeps instead of 20) or by planning only over visited slots. It must also avoid CE-256's SpaceInvaders/Seaquest regression, which Oracle-256 roughly halves (−0.60 vs −1.29).
3. **Ship `ND_CE_DESC=exact|oracle` plus `ND_CE_DIAG` as opt-in tools** (patch follows). Exact removes R30's merge and junk-slot failure modes at 8% compute and is the descriptor to build the capacity work on. It is not a deployment default.

## Checks
- **Flag-off CMA sha:** **0ce20b35…** on clean HEAD 5906f22 *and* with the patch (hist −1.0617 / −1.0297 / −1.0597). **f7e45a77 does not reproduce in this container** (pip jax/jaxlib 0.12.1 CPU, numpy 2.5.5, gymnax 1.1.0 forced onto jax 0.12). The patch is flag-off bitwise vs HEAD; please re-check f7e45a77 on the reference machine.
- **`ND_CE_PLAN=1` default:** patched curves are bitwise equal to HEAD (MemoryChain, 2 seeds).
- **Trimmed patch vs prototype:** the trimmed exact path is bitwise equal to the prototype used in the main run (FourRooms, 2 seeds).

Nothing was committed or pushed. The repo working tree has been restored. Nothing was written to checkpoints/ or artifacts/; the bitwise checks wrote /tmp/x*.pkl. All my processes are stopped.

Files are under `/tmp/claude-0/s/669735458561/scratchpad/r35/`:
- `out/*.json`: per-cell results with curves and timings.
- `R35_full_prototype.diff`: every variant (nophase, recenter, evict, sparse, fast).
- `R35_recommended.diff`: the trimmed patch.
