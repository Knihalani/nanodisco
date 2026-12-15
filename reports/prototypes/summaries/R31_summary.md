# R31 (final): CE planning (ND_CE_PLAN) on the 17-env deployment benchmark

## Bottom line
Yes. On the real deployment suite, CE planning improves the final metric clearly and consistently on both artifacts.
- At α=3, no env gets clearly worse on v2. On v11exp, one env (DiscountingChain) gets slightly worse, by 0.0001 absolute.
- I recommend α=3. It is the only α that is strongly positive on both artifacts.
- α=1 is best on v11exp but much weaker on v2.

## Setup
- **Harness:** `suite.run_bench_seeds(env, art, seeds, inner_steps=400)`, exact path, with KEY_EMA=True and ITER_READS=1. final = mean of the last 4 greedy validation points; peak is also recorded.
- **Seeds:** 16 paired seeds (0–15) per env and arm, all 17 `final_bench.ENVS`.
- **Machine:** CPU only, 4 cores, 2 env processes at a time. Branch at commit 9f31c81, no commits made.

## Sanity check
`ND_CE_PLAN=1 ND_CE_ALPHA=0` is bitwise identical to A (all 16 seeds, tied 16/0/0) on Breakout-MinAtar, Catch-bsuite and MemoryChain-bsuite.

## Aggregate (final metric)
z = per-env mean paired difference / pooled seed SD of the two arms, winsorised at ±3. CIs are bootstrap over envs. ++ = per-env bootstrap 95% CI above 0; ** = CI below 0.

### v11exp
| Arm | Mean z [95% CI] | Median z | Improved / worse / tied | ++ | ** |
|---|---|---|---|---|---|
| C, α=3 | +0.47 [+0.17, +0.77] | +0.30 | 11 / 4 / 2 | 8 | 1 (DiscountingChain) |
| B, α=1 | +0.57 [+0.35, +0.80] | +0.45 | 14 / 1 / 2 | 8 | 0 |
| D, α=0.3 | +0.22 [+0.06, +0.41] | +0.11 | 11 / 4 / 2 | 5 | 0 |

### v2 (final_bench default)
| Arm | Mean z [95% CI] | Median z | Improved / worse / tied | ++ | ** |
|---|---|---|---|---|---|
| C, α=3 | +0.60 [+0.37, +0.85] | +0.48 | 14 / 0 / 3 | 9 | 0 |
| B, α=1 | +0.22 [+0.06, +0.40] | +0.16 | 9 / 5 / 3 | 5 | 0 |

Normalising by arm A's SD alone gives the same direction, but the mean blows up (+12 to +27) because A's SD is near 0 on DeepSea and FourRooms. Use the pooled, winsorised figures.

## Per-env table: C−A on final, mean [95% CI], up/down/tied over 16 seeds

### v11exp
| Env | A mean | C−A [95% CI] | Up/down/tied | Flag |
|---|---|---|---|---|
| Breakout | .0210 | −.0028 [−.018, +.013] | 6/7/3 | |
| Asterix | .0055 | +.0014 [+.0009, +.0020] | 14/2/0 | ++ |
| Freeway | .0010 | +.0020 [+.0006, +.0038] | 9/1/6 | ++ |
| Seaquest | .0004 | +.0003 [−.0005, +.0009] | 8/4/4 | |
| SpaceInvaders | .0148 | +.0312 [+.011, +.055] | 10/2/4 | ++ |
| Catch | .0908 | −.0026 [−.012, +.007] | 6/8/2 | |
| DeepSea | −.0007 | +.0645 [+.036, +.092] | 16/0/0 | ++ |
| MemoryChain | .0368 | +.0029 [−.038, +.040] | 9/6/1 | |
| UmbrellaChain | .0178 | +.0819 [+.061, +.103] | 15/0/1 | ++ |
| DiscountingChain | .0026 | −.0001 [−.0001, −.0000] | 1/6/9 | ** |
| MNISTBandit | −.6785 | +.0224 [+.013, +.032] | 13/3/0 | ++ |
| SimpleBandit | .4996 | +.0007 [−.0008, +.0023] | 9/6/1 | |
| CartPole | 1.000 | 0 | 0/0/16 | ceiling |
| Acrobot | −.9991 | −.0001 [−.001, +.001] | 5/7/4 | |
| MountainCar | −1.000 | 0 | 0/0/16 | floor |
| FourRooms | .0004 | +.0060 [+.0036, +.0083] | 10/2/4 | ++ |
| FrozenLake | .0041 | +.0021 [+.0005, +.0036] | 10/5/1 | ++ |

### v2
| Env | A mean | C−A [95% CI] | Up/down/tied | Flag |
|---|---|---|---|---|
| Breakout | .0157 | +.0010 [−.014, +.015] | 7/5/4 | |
| Asterix | .0052 | +.0018 [+.0015, +.0021] | 16/0/0 | ++ |
| Freeway | .0027 | +.0024 [+.0007, +.0043] | 10/2/4 | ++ |
| Seaquest | .0001 | +.0007 [+.0003, +.0012] | 13/3/0 | ++ |
| SpaceInvaders | .0654 | +.0377 [+.006, +.071] | 9/4/3 | ++ |
| Catch | .0914 | +.0085 [−.001, +.019] | 10/3/3 | |
| DeepSea | −.0006 | +.0253 [+.004, +.050] | 9/4/3 | ++ |
| MemoryChain | .0000 | +.0464 [+.017, +.080] | 7/1/8 | ++ |
| UmbrellaChain | .0003 | +.0469 [+.029, +.067] | 14/0/2 | ++ |
| DiscountingChain | .0026 | +.0000 [−.0001, +.0001] | 3/4/9 | |
| MNISTBandit | −.7558 | +.0453 [+.039, +.052] | 16/0/0 | ++ |
| SimpleBandit | .5000 | +.0006 [−.001, +.002] | 4/1/11 | |
| CartPole | | 0 | | ceiling |
| Acrobot | | +.0003 (n.s.) | | |
| MountainCar | | 0 | | floor |
| FourRooms | .0000 | +.0026 [+.0007, +.0048] | 10/1/5 | ++ |
| FrozenLake | .0036 | +.0015 [−.0000, +.0031] | 9/4/3 | |

### Other arms (v11exp unless noted), envs with CI above 0
- **B, α=1:** Asterix, Freeway, Catch (+.0135), DeepSea (+.082), UmbrellaChain (+.043), MNISTBandit (+.049, z=+3.0), SimpleBandit, FourRooms.
  - MemoryChain +.040, with the CI just touching 0.
  - Worst is DiscountingChain at −0.07 SD, n.s.
- **B, α=1 on v2:** only Asterix, Seaquest, MNISTBandit, FourRooms and FrozenLake are ++. SpaceInvaders, Catch and UmbrellaChain are slightly negative (n.s.).
- **D, α=0.3:** small gains; MNISTBandit, Asterix, Freeway, UmbrellaChain and DeepSea are ++.

### Peak metric
- Similar picture to final. v2 C has 9 envs ++ and none negative, including MemoryChain peak +0.154 (z +3.7).
- The only ** on peak is v11exp C on Acrobot, −0.0016 (A ≈ −0.999, near the floor).

## Envs where CE hurts
- **DiscountingChain:** −0.0001 absolute at α=3 on v11exp (CI below 0). It is null on v2 and at α=1.
- **Acrobot:** peak only, v11exp at α=3, a tiny amount.
- Nothing else is significantly negative in any arm.

## α recommendation
Use **α=3** (the default in ND_CE_ALPHA is 1.0, so set it explicitly).
- It is robustly positive on both artifacts: z ≈ +0.5 to +0.6, with 0–1 envs significantly worse.
- α=1 is marginally better on v11exp but loses most of its gain on v2.
- α=0.3 is too weak.

## Diagnostics
Slot usage is from a separate re-run of training, α=3, seeds 0–1, final memory, 32 lanes.

### Pixel MinAtar
- All 64 slots are saturated in 100% of lanes for Breakout, SpaceInvaders and Asterix.
- Effective slots (exp of visit entropy) are about 41, 31 and 57 respectively.
- Saturation does not stop the gains: Asterix, Freeway and SpaceInvaders are ++ on both artifacts, and Seaquest is ++ on v2.
- Breakout is neutral.

### Catch
- Also saturated (64 slots, about 50 effective).
- With 64 slots it is neutral; with ND_CE_SLOTS=256 it becomes **+.0192 [+.010, +.029], 10/0/6, z +0.95**.
- Saturation is the limiting factor there.

### Saturation follow-up (v11exp, α=3, 16 seeds)
| Setting | Breakout | Catch | SpaceInvaders | DiscountingChain | Wall |
|---|---|---|---|---|---|
| 64 slots (C) | −0.11 | −0.13 | +1.44 | −0.65 | 1× |
| SLOTS=256 | +0.35 (n.s.) | +0.95 ++ | +0.95 (n.s.) | −0.34 (n.s.) | about 2× (268–335 s vs 130–170 s per env) |

- θ=0.8 and θ=0.95 are about the same as θ=0.9, except SpaceInvaders, which is +2.5 SD under both (probably seed noise).
- SLOTS=256 is worth a wider test, but it is not a free win.

### Partial observability
- **MemoryChain:** uses only 9–11 slots. v11 C is null; v11 B gives +.040 (borderline); v2 C gives +.046 ++ (A ≈ 0) and peak +.154.
- **UmbrellaChain:** uses 17–21 slots and is strongly ++ on both artifacts.
- The CE model does not have to resolve the hidden state to help.

### DiscountingChain and SimpleBandit
- All 64 slots are used, but there are only about 2 (DiscountingChain) and about 1.1 (SimpleBandit) effective slots.
- 76–85% of slot-action pairs have fewer than 3 visits.
- These look like junk slots. The likely mechanism: EMA-centring plus renormalising a near-constant descriptor turns small key drift into random directions.
- This is the one failure mode I found. It is harmless in magnitude here.

### Stochastic envs
- MNISTBandit is the largest consistent gain (16/0 on v2, z +3.3).
- FrozenLake (slippery) is small positive.
- SimpleBandit is null.

## Caveats
- **Absolute effects are small** in raw returns: per-step normalised reward, e.g. Asterix +0.0018.
- **Large z-gains on DeepSea and FourRooms** come from baselines near 0.
- **No information from CartPole, MountainCar or Acrobot:** these sit at ceiling or floor in every arm.
- **CIs are not corrected for multiple comparisons.** 34 env×artifact cells per arm, so about 1–2 ++ per arm could be chance. The sign counts (14/0/3 for v2 C) are the robust evidence.
- **Slot diagnostics** use 2 seeds only.

## Wall time (CPU)
Totals over 17 envs × 16 seeds, 2 envs in parallel on 4 cores:

| Arm | v11exp | v2 |
|---|---|---|
| A | 49.3 min | 47.2 min |
| B | 48.5 min | 56.0 min |
| C | 50.5 min | 58.5 min |
| D | 48.4 min | — |

- CE overhead is about +2–25%: roughly 0–30 s per env per 16 seeds, and more on the bandits. Seaquest is the slowest at about 12–14 min per arm.
- SLOTS=256 roughly doubles wall time.
- The whole R31 run took about 4.7 h elapsed (about 7.3 h of summed process wall time).

## Files
Per-cell JSONs (with full curves), tables and scripts are under `/tmp/claude-0/s/022784908652/scratchpad/r31/`:
- tables: `v11_table.txt`, `v2_table.txt`
- results: `out/*.json`
- scripts: `run_one.py`, `analyze.py`, `diag.py`

All my processes have been stopped. Nothing was committed or pushed.
