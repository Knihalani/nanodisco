# R36 summary: CE capacity at CE-64 cost (exact descriptor 128/256 slots + warm-started VI)

*Saved verbatim from the R36 session's report (2026-12-16). Scripts: `reports/prototypes/R36/`.*

## Bottom line
- **Capacity with the exact descriptor and warm-started VI is affordable.** Exact-256 with warm 2-sweep VI (ex256w2) costs **x1.144** pure compute vs CE-64. Oracle-256 (20 sweeps) costs x1.97, so warm VI removes about 85% of the 256-slot overhead. Exact-128 with warm 2-sweep VI (ex128w2) costs **x1.00**.
- **On aggregate, ex256w2 recovers about half of the Oracle-256 headroom.** It scores **+0.15 z vs CE-64 [-0.25, +0.50]**; Oracle-256 is +0.27 [-0.15, +0.69] (R35: +0.29). Against off, ex256w2 is +0.96 and the **only arm with 11/11 envs up** (CE-64 +0.82, Oracle-256 +1.03).
- **It does not fix the SpaceInvaders/Seaquest regression.** Under ex256w2, SpaceInvaders is −1.06 and Seaquest −0.80, both with CI < 0. That is as bad as CE-256 in R35 (−1.29/−1.34) and no better than Oracle-256 here (−0.63/−0.93, also CI < 0).
- **The gain is a trade between env families.** Capacity helps bsuite/misc (ex256w2 **+0.47 [+0.21, +0.73]**) and hurts MinAtar (−0.22 [−0.81, +0.38]); Breakout is the one MinAtar env that gains.
- **Against the bar** (>= +0.15 z vs CE-64 at <= x1.15 pure compute), **ex256w2 meets both only on point estimates:** +0.154 at x1.144. The CI spans 0 and the pixel regression remains, so this is not a robust pass. Every other arm misses.
- **More sweeps do not help:** ex256w5 vs ex256w2 is −0.05 [−0.21, +0.10]. **Warm VI on its own costs a little:** ce64w2 vs CE-64 is −0.07 to −0.10 (n.s.), the same trend as §35.

## Setup
- HEAD a64fbf2, unmodified; scratch venv with jax/jaxlib 0.12.1 CPU, numpy 2.5.5, gymnax 1.1.0 (same stack as R35).
- Artifact v2; `suite.run_bench_seeds` exact path, inner_steps 400, B32, H20, KEY_EMA=True, ITER_READS=1; 16 paired seeds (0–15); α = 3.
- 11 envs as R35. R35 harness (run_one/jobq/analyze/zmat/cost), 2 cells in parallel, 77 main cells.
- z = paired mean diff / pooled seed SD, winsorised ±3; bootstrap CI over envs.
- Arms:
  - **off:** CE off.
  - **ce64:** CE default.
  - **ex128w2:** exact descriptor, 128 slots, warm VI, 2 sweeps, FAST.
  - **ex256w2:** as ex128w2 with 256 slots.
  - **ex256w5:** as ex256w2 with 5 sweeps.
  - **orc256:** oracle descriptor, 256 slots, 20 sweeps, no warm.
  - **ce64w2:** key descriptor, 64 slots, warm VI, 2 sweeps, FAST.
- **Sanity checks:**
  - Smoke test (2 seeds, K40, Catch): all 7 arms run and stay finite.
  - `bench/check_cma_bitwise.py` on clean HEAD in this container gives sha **0ce20b35…** (hist −1.0617 / −1.0297 / −1.0597), identical to R35's container. f7e45a77 does not reproduce here.
- **Container restart mid-run (about 01:11):**
  - Cells finished before it: off, ce64, ex128w2, ex256w2, orc256, and ce64w2 on Asterix and SimpleBandit.
  - Cells run after it: the other 9 ce64w2 cells and all of ex256w5.
  - The new host's XLA:CPU numerics differ. A ce64 rerun there differs from the original on 7/11 envs, though each host is bitwise deterministic across repeats. Machine noise is mean |z| 0.15 per env and +0.08 [−0.03, +0.21] aggregate.
  - So I reran ce64 on all 11 envs on the new host (cal_ce64). ce64w2 and ex256w5 are reported against a **same-host** ce64 baseline (the "same-host" column) as well as the original ce64 (the "cross-host" column).

## Aggregate z [95% CI over envs]
| Arm | vs off | vs CE-64 | MinAtar (5) vs CE-64 | bsuite/misc (6) vs CE-64 | up/down/tie vs CE-64 |
|---|---|---|---|---|---|
| CE-64 | +0.82 [+0.36, +1.40] (9/2/0) | — | — | — | — |
| ex128w2 | +0.83 [+0.34, +1.40] | +0.07 [−0.17, +0.33] | −0.21 [−0.41, +0.04] | **+0.30 [+0.01, +0.63]** | 4/5/2 |
| **ex256w2** | **+0.96 [+0.53, +1.46] (11/0/0)** | **+0.15 [−0.25, +0.50]** | −0.22 [−0.81, +0.38] | **+0.47 [+0.21, +0.73]** | 6/4/1 |
| ex256w5 (same-host) | — | −0.01 [−0.41, +0.39] | −0.39 [−0.94, +0.24] | +0.30 [−0.13, +0.76] | — |
| ex256w5 (cross-host) | +0.86 [+0.39, +1.37] | +0.08 [−0.30, +0.46] | −0.30 | +0.40 [+0.03, +0.79] | 4/5/2 |
| orc256 | +1.03 [+0.57, +1.56] | +0.27 [−0.15, +0.69] | −0.05 [−0.68, +0.80] | **+0.54 [+0.21, +0.87]** | 6/3/2 |
| ce64w2 (same-host) | — | −0.10 [−0.24, +0.05] | −0.10 | −0.09 | — |
| ce64w2 (cross-host) | +0.75 [+0.31, +1.24] | −0.07 [−0.17, +0.05] | −0.14 | −0.00 | 2/5/4 |

Two more paired comparisons:
- ex256w2 vs ce64w2: +0.23 [−0.14, +0.55]. ce64w2 is mostly from the other host, so treat this as indicative.
- ex256w5 vs ex256w2: −0.05 [−0.21, +0.10]. ex256w5 is entirely from the other host, so the same caution applies.

CE-64 vs off is +0.82 here vs +0.71 in R35, with the same seeds. Different host numerics: Asterix +2.99 vs +2.58, Seaquest +1.34 vs +0.53.

## Per-env z vs CE-64
`+` = per-env CI > 0; `-` = CI < 0. ex256w5 and ce64w2 use the same-host baseline.

| env | ex128w2 | ex256w2 | ex256w5 | orc256 | ce64w2 |
|---|---|---|---|---|---|
| Breakout | +0.29 | **+0.93+** | +0.70+ | +1.53+ | −0.06 |
| Asterix | −0.14 | −0.09 | −0.64 | +0.02 | −0.40 |
| Freeway | −0.35- | −0.09 | −0.00 | −0.25- | +0.30 |
| Seaquest | −0.32- | **−0.80-** | −1.15- | −0.93- | −0.02 |
| SpaceInvaders | −0.52 | **−1.06-** | −0.88- | −0.63- | −0.32- |
| Catch | +0.37 | **+0.92+** | +1.09+ | +1.07+ | +0.36 |
| DeepSea | −0.05 | +0.22 | −0.44- | +0.18 | −0.44- |
| DiscountingChain | −0.11 | +0.49 | −0.13 | +0.25 | −0.21 |
| SimpleBandit | 0 | 0 | 0 | 0 | 0 |
| FourRooms | +0.90+ | **+0.81+** | +0.94+ | +1.09+ | −0.02 |
| MemoryChain | +0.70+ | +0.35 | +0.36 | +0.64+ | −0.26 |
| **mean** | +0.07 | **+0.15** | −0.01 | +0.27 | −0.10 |

The cross-host values for ex256w5 are Breakout +0.77+, Asterix −0.21, Freeway −0.22, Seaquest −1.02-, SpaceInvaders −0.82-, Catch +1.09+, DeepSea −0.05, DiscountingChain −0.13, FourRooms +0.94+ and MemoryChain +0.53. For ce64w2 they are 0.00, −0.40, +0.09, −0.16, −0.23, +0.36, −0.05, −0.21, −0.02 and −0.11, in the same env order.

## Per-env z vs off (original host; ex256w5 and ce64w2 cross-host)
| env | CE-64 | ex128w2 | ex256w2 | ex256w5 | orc256 | ce64w2 |
|---|---|---|---|---|---|---|
| Breakout | −0.19 | +0.04 | +0.62 | +0.52 | +1.04+ | −0.18 |
| Asterix | +2.99+ | +2.41+ | +2.83+ | +2.34+ | +2.58+ | +2.45+ |
| Freeway | +0.44+ | +0.08 | +0.35+ | +0.24 | +0.20 | +0.55+ |
| Seaquest | +1.34+ | +0.86+ | +0.69+ | +0.62+ | +0.54+ | +1.43+ |
| SpaceInvaders | +1.40+ | +0.74+ | +0.30 | +0.52+ | +0.69+ | +1.10+ |
| Catch | +0.69 | +0.93+ | +1.35+ | +1.44+ | +1.43+ | +0.99+ |
| DeepSea | +0.55 | +0.45 | +0.72+ | +0.45 | +0.69+ | +0.45 |
| DiscountingChain | −0.27 | −0.37 | +0.23 | −0.40 | 0.00 | −0.50 |
| SimpleBandit | +0.25 | +0.25 | +0.25 | +0.25 | +0.25 | +0.25 |
| FourRooms | +0.62+ | +1.33+ | +1.17+ | +1.33+ | +1.51+ | +0.70+ |
| MemoryChain | +1.25+ | +2.45+ | +2.02+ | +2.21+ | +2.45+ | +1.06+ |
| **mean [CI]** | +0.82 [+0.36, +1.40] | +0.83 [+0.35, +1.39] | **+0.96 [+0.53, +1.44]** | +0.86 [+0.40, +1.37] | +1.03 [+0.57, +1.54] | +0.75 [+0.32, +1.23] |

## Cost
**Pure compute** is the fair measure. Setup:
- `ND_CE_ALPHA=0`, Asterix + Catch, 4 seeds, 2 repeats, NPAR=1, all on the new host.
- Trajectories are bitwise identical to off, and each arm's two repeats are bitwise identical.
- Table values are exec s, minimum over the 2 repeats, summed over the two envs.

| arm | Asterix r1/r2 | Catch r1/r2 | sum | vs CE-64 | CE overhead over off |
|---|---|---|---|---|---|
| off | 28.1/26.8 | 15.7/18.9 | 42.4 | x0.900 | — |
| CE-64 | 31.5/30.6 | 16.5/19.5 | 47.1 | x1.000 | +4.7 s |
| ex128w2 | 29.6/30.2 | 17.4/20.7 | 47.1 | **x0.998** | +4.6 s |
| ex256w2 | 34.7/36.8 | 19.2/23.9 | 53.9 | **x1.144** | +11.5 s |
| ex256w5 | 35.0/38.8 | 20.9/23.0 | 55.9 | x1.186 | +13.5 s |
| orc256 | 58.5/63.4 | 34.3/40.3 | 92.9 | x1.970 | +50.4 s |
| ce64w2 | 28.3/29.7 | 15.7/18.3 | 44.0 | x0.934 | +1.6 s |

Repeat noise is up to ±3 s per cell (Catch r2 was uniformly slower).

**Main run** (16 seeds, 2 cells in parallel; total compile/exec s over 11 envs):

| | off | CE-64 | ex128w2 | ex256w2 | orc256 | ex256w5* | ce64w2* | CE-64 same-host* |
|---|---|---|---|---|---|---|---|---|
| total | 72/1618 | 71/1638 | 72/1688 | 70/1873 | 73/3221 | 164/4087 | 147/2645 | 92/2054 |
| exec vs CE-64 | x0.99 | x1.00 | x1.03 | **x1.14** | x1.97 | x1.99 (same-host) | x1.29 (same-host) | — |

\* These cells ran on the new host right after the restart. That window was visibly loaded: compile time was ×1.6–2.3 for the same programs. **Their main-run exec ratios are not trustworthy; use the pure-compute ratios.** The original-host arms agree with pure compute: ex128w2 x1.03 vs x1.00, ex256w2 x1.14 vs x1.144, orc256 x1.97 vs x1.97.

## Recommendation
1. **Nominally yes: ex256w2 (ND_CE_DESC=exact ND_CE_SLOTS=256 ND_CE_WARM=1 ND_CE_SWEEPS=2 ND_CE_FAST=1) meets the bar.** It gives +0.154 z vs CE-64 at x1.144 pure compute (x1.14 main run), and it is the best off-relative arm short of the oracle (+0.96, 11/11 envs up).
   - The pass is marginal on both thresholds, and the CI [−0.25, +0.50] spans 0.
   - The SpaceInvaders/Seaquest regression it was meant to avoid is still there (−1.06/−0.80, CI < 0).
   - **I would not switch the default on this evidence.** If the owner wants to adopt it, a confirmation run on a second artifact (v11exp) or a second seed block (16–31) is needed first.
2. **ex128w2 is the free option:** x1.00 compute and +0.07 z overall. On bsuite/misc it is +0.30 [+0.01, +0.63] (FourRooms and MemoryChain CI > 0). On MinAtar it is −0.21 (Freeway and Seaquest CI < 0).
3. **The structural finding is that capacity helps where distinct-state counts are small and hurts on pixel envs.** The exception is Breakout, where it helps. The oracle descriptor shows the same MinAtar loss, so this is capacity, not descriptor quality.
   - Next experiment to try: capacity without the pixel loss. Options:
     - Slot count tied to the observed distinct-state rate, e.g. open new slots only while blocked-rate is low.
     - Keep the key descriptor's generalising nearest-centroid assignment once the lane is full, instead of exact-only.
     - Cap α on lanes that are saturated.
   - Choosing the slot count per env family would give about +0.26 z here, but that is post-hoc selection.
4. **Do not use more sweeps:** ex256w5 is no better than w2 (−0.05) and costs more. **Warm VI is not free in quality:** −0.07 to −0.10 at 64 slots (n.s.), consistent with §35. Its value here is only as the enabler for 256 slots.

## Caveats
- **Container restart:** ex256w5 and 9/11 ce64w2 cells ran on a host with different XLA:CPU numerics. Their same-host comparisons use a rerun CE-64 baseline. Cross-host machine noise (CE-64 vs itself) is mean |z| 0.15 per env, +0.08 aggregate. Their main-run timings are contaminated by host load.
- **Single artifact (v2), single 16-seed block.** CE-64 vs off came out at +0.82 vs R35's +0.71 for the same seeds, because the host differs from R35's. The relative ordering (orc256 > ex256w2 > ex128w2 ≈ ex256w5 > CE-64 > ce64w2) is the robust part.
- **Pure compute uses 2 envs (Asterix, Catch) only.** SimpleBandit and DiscountingChain had larger main-run ratios for ex256w2: x1.18 and x1.11 vs CE-64.
- Not run: any eviction/merge variant, v11exp, GPU timing.
- Nothing committed or pushed. Nothing written to checkpoints/ or artifacts/. The bitwise check wrote /tmp/x.pkl. No processes are left running.
- Per-cell JSONs (curves, timings) were in the R36 session's scratchpad (not preserved).
