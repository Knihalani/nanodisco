# INT stack perf A/B: int (0f5e89d) vs base (9d056a9)

> Note (2026-12-15): these timings are for the pre-fix HEAD 0f5e89d. The review fixes that were amended in (now HEAD b2a6199, see BUILD.md "Review fixes") are bitwise on every fingerprint part and leave the timed default paths unchanged, except for a tiny (H,3H) op in `cell_zero_state`. They were not re-timed.

- **int:** `INT/tree`, branch `int`, HEAD 0f5e89d (19 commits, L1 to L5).
- **base:** `INT/base_perf`, a `git clone --shared` of /home/user/nanodisco checked out at 9d056a9 (branch `base_perf`).
- **Setup:** JAX 0.12.1 CPU, 4 shared vCPUs, JAX_PLATFORMS=cpu, XLA_PYTHON_CLIENT_MEM_FRACTION=0.1.
- **Flags:** all at their defaults. LL1 ND_* flags are on. PROJ_READ is inert because no caller passes proj_dim. P5 solver is `original`. exact_engine=True.
- **Files:** raw data and scripts are in `INT/perf/`. Nothing is left running, and the temporary compile-cache dirs were deleted.

## Headline

| measure | base | int | change |
|---|---|---|---|
| perf_gate discrete tps (quiet rounds 1-3, median) | 91.7k | 99.2k | **+8.3%** (paired 1.064 to 1.086) |
| perf_gate continuous tps, geomean (quiet rounds 1-3) | 31.7k | 34.9k | **+8.3%** (paired 1.018 to 1.130) |
| perf_gate, all 12 rounds (load 1.3 to 9.7), median of paired ratios | | | discrete **+8.4%** [0.67 to 1.44], continuous **+13.4%** [0.71 to 1.42] |
| T4-proxy kernels/step, discrete (gate B64 and prod v10 B24/1024 slots) | 1057 / 1028 | 797 / 765 | **-24.6% / -25.6%** |
| T4-proxy cont cmemory B32: kernels/step, bytes/trans, FLOPs/trans | 2066, 198.5 KB, 2.890 M | 1973, 160.3 KB, 2.692 M | **-4.5%, -19.2%, -6.8%** |
| groups CMA steady-state s/gen (small config, quiet) | 0.48 | 0.41 | **-15%** (from the P1a E1 dedupe; exact_engine=off gives 0.48) |
| groups phase-2 compile (new seed + train_keys, persistent cache on), init + gen0 | 21.3 s | 6.3 s | **-70%** (P1a E2 cache-stable programs) |
| groups phase-1 cold compile, init + gen0 | 29.9 s | 32.5 s | **+9%** (also there with exact_engine=off, 33.3 s, so it comes from the inner-loop patches, not P1a) |

Quality held across every perf_gate run:
- The int fingerprint matched reports/throughput_baseline.json (PASS) in all 12 rounds, and it was identical from run to run.
- Int vs base on the gate fingerprint:
  - discrete val and param_norm: identical.
  - continuous: val ≤4.7e-10, losses ≤1.8e-7.

## (1) perf_gate full (7 repeats, best-of-7, discrete B64 + continuous B32), 12 interleaved rounds

- **Runner:** `perf/ab_gate.sh`. Odd rounds ran base then int, even rounds int then base. Each run used `python bench/perf_gate.py --json-out ...` in its own tree, sequentially, about 25-40 s per run.
- **Load:** recorded from /proc/loadavg before and after each run. Other jobs started during round 4, and load climbed to 7-10 for rounds 5-12.
- **Analysis:** `perf/analyze_gate.py`.

| round | mean load | disc base | disc int | ratio | cont base | cont int | ratio | cbandit ratio | cmemory ratio |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.3 | 87100 | 94565 | 1.086 | 31656 | 35762 | 1.130 | 1.199 | 1.065 |
| 2 | 1.4 | 91658 | 99240 | 1.083 | 30200 | 32695 | 1.083 | 1.119 | 1.048 |
| 3 | 1.3 | 98224 | 104543 | 1.064 | 34243 | 34860 | 1.018 | 1.021 | 1.015 |
| 4 | 2.0 | 64517 | 93055 | 1.442 | 24251 | 30313 | 1.250 | 1.248 | 1.252 |
| 5 | 4.8 | 46656 | 53149 | 1.139 | 20668 | 29371 | 1.421 | 1.624 | 1.244 |
| 6 | 6.0 | 46263 | 66637 | 1.440 | 21141 | 25865 | 1.223 | 1.085 | 1.380 |
| 7 | 6.7 | 55151 | 57671 | 1.046 | 23355 | 31927 | 1.367 | 1.187 | 1.574 |
| 8 | 7.1 | 47992 | 67915 | 1.415 | 23322 | 24695 | 1.059 | 1.415 | 0.792 |
| 9 | 7.0 | 81969 | 55203 | 0.673 | 20701 | 23582 | 1.139 | 1.027 | 1.264 |
| 10 | 7.6 | 48816 | 68805 | 1.409 | 20886 | 25685 | 1.230 | 1.264 | 1.197 |
| 11 | 7.5 | 50463 | 40352 | 0.800 | 26720 | 18977 | 0.710 | 0.581 | 0.869 |
| 12 | 9.7 | 40004 | 42773 | 1.069 | 17023 | 18232 | 1.071 | 0.971 | 1.182 |

Round 4 base was hit by the load ramp: load went 1.4 to 3.6 during the run. So rounds 1-3 are the only clean rounds.

| subset | metric | base median [min-max] | int median [min-max] | median paired ratio [min-max] |
|---|---|---|---|---|
| quiet, rounds 1-3 | discrete | 91658 [87100-98224] | 99240 [94565-104543] | **1.083** [1.064-1.086] |
| | cont geomean | 31656 [30200-34243] | 34860 [32695-35762] | **1.083** [1.018-1.130] |
| | cbandit | 30710 [30236-34817] | 35551 [34361-36246] | 1.119 [1.021-1.199] |
| | cmemory | 33142 [29698-33678] | 34182 [31111-35286] | 1.048 [1.015-1.065] |
| all 12 | discrete | 52807 [40004-98224] | 67276 [40352-104543] | 1.084 [0.673-1.442] |
| | cont geomean | 23338 [17023-34243] | 27618 [18232-35762] | 1.134 [0.710-1.421] |
| | cbandit | 25711 [18032-35129] | 30114 [17505-36246] | 1.153 [0.581-1.624] |
| | cmemory | 20801 [16070-33678] | 25075 [17653-35286] | 1.189 [0.792-1.574] |
| loaded, rounds 5-12 | discrete | 48404 | 56437 | 1.104 [0.673-1.440] |
| | cont geomean | 21013 | 25190 | 1.181 [0.710-1.421] |

How to read this:
- Under quiet conditions, int is consistently about 8% faster on both discrete and continuous. All 3 quiet rounds favour int on every workload.
- Under load, the median gain looks larger (+10 to +18%), but single rounds range from 0.67x to 1.44x. Read the loaded numbers as "not worse", not as a larger speedup.
- ref_probe (512³ matmul) swung between 84 and 378 GFLOP/s across runs, which confirms the contention.
- These match the per-workstream claims:
  - LL2 called perf_gate discrete NEUTRAL on CPU. Here the combined L2+L3 gives about +8%.
  - LL4 reported about +8% continuous at B32.

## (2) perf_counts T4 proxy: kernels/step, bytes/transition, FLOPs/transition

- **Method:** `perf/counts_prod.py` drives `bench/perf_counts.py`'s `analyze()`/`metrics()`. It uses the unrolled-threefry default and timing-free compiled-HLO analysis, so the counts are deterministic.
- **Workloads:**
  - Gate shapes, which are perf_counts' defaults.
  - Continuous at B128.
  - Discrete production shape: v10 artifact with `apply_artifact_arch`, KEY_EMA=True, ITER_READS=1, 1024 slots, fresh agent (fval_v4 recipe), inner_steps 4.
- **Logs:** `perf/counts_{base_perf,tree}.log`.

| workload | kernels/step base → int | Δ | bytes/trans KB base → int | Δ | FLOPs/trans M base → int | Δ |
|---|---|---|---|---|---|---|
| discrete gate (v1, B64, 512 slots) | 1056.8 → 796.5 | **-24.6%** | 95.5 → 94.7 | -0.8% | 1.191 → 1.191 | 0 |
| discrete prod v10 det B24 1024 slots | 1028.2 → 765.0 | **-25.6%** | 150.3 → 150.0 | -0.2% | 1.978 → 1.978 | 0 |
| discrete prod v10 stoch B24 1024 slots | 1028.2 → 765.0 | **-25.6%** | 150.3 → 150.0 | -0.2% | 1.978 → 1.978 | 0 |
| discrete prod v10 stoch B64 1024 slots | 1078.2 → 814.0 | **-24.5%** | 147.2 → 145.9 | -0.9% | 1.978 → 1.978 | 0 |
| cont cbandit B32 | 1756.8 → 1663.5 | -5.3% | 197.9 → 159.8 | **-19.3%** | 2.883 → 2.685 | **-6.9%** |
| cont cmemory B32 | 2065.8 → 1972.5 | -4.5% | 198.5 → 160.3 | **-19.2%** | 2.890 → 2.692 | **-6.8%** |
| cont cbandit B128 | 1760.3 → 1667.0 | -5.3% | 195.6 → 155.3 | **-20.6%** | 2.883 → 2.685 | **-6.9%** |
| cont cmemory B128 | 2067.8 → 1974.5 | -4.5% | 196.1 → 155.8 | **-20.5%** | 2.890 → 2.692 | **-6.8%** |

Notes:
- **Discrete:** the kernel cut is LL2 (C2 env-RNG hoist, C1 validation hoist, C3, C7). It reproduces LL2's 1057 → 795.5 almost exactly; int has 1 extra kernel from L3.
- **Discrete bytes and FLOPs:** the LL1 retrieval changes (WKQ, COLSCATTER) barely move them at these shapes. perf_counts counts only dot/conv FLOPs. COLSCATTER's CPU gain at 1024 slots does not show up in this proxy.
- **Continuous:** the cuts are LL4. cmemory B32 bytes and FLOPs match LL4's 162.6 KB and 2.692 M. Kernels are -93 here vs LL4's -54, because the L2 C2/C3 patches also touch the shared agent/env paths.

## (3) blackbox_groups generation wall time (small config)

Config:
- `cma_refine_groups(rule_episodic, v1 rule, {value_dim 64, slots 512}, batch=8, scen_per_group=1, pop=4, inner_steps=10, groups=(base16, fewact), adversarial=True, pi_scale_pieces=PI, log=False)`.
- **Phase 1:** seed 0 with default train_keys.
- **Phase 2:** in the same process; seed 1 (and, in the persistent-cache runs, train_keys = pi_out, pi_gain, lr_scale, write_gate).

Arms:
- **base:** 9d056a9.
- **on:** int with exact_engine=True, the default.
- **off:** int with exact_engine=False. The off arm isolates P1a from the rest of the stack.

Timing method (scripts `perf/groups_time.py`, `perf/groups_time_pc.py`):
- Generation boundaries are timestamped by intercepting the `np.linalg.eigh` call at the top of each generation.
- `init` = from the call to the first generation: setup, val-program compile and the initial val eval.
- `gen0` = includes the population-program compile.
- `steady` = median of gens 1..N-2. The last gen is excluded because it contains the final snapshot.

### 3a. Persistent compile cache on (`nanodisco.compilecache.enable`, a fresh empty dir per run): the production configuration

- 5 rounds of base/on, plus 2 rounds of off, interleaved. Load was 1.1 to 2.7 (quiet).
- Runner: `perf/ab_groups_pc.sh`. Results: `perf/ab_groups_pc.txt` and `perf/groupspc_*.json`.

| phase | arm | n | init s | gen0 s | init+gen0 s | phase total s | steady s/gen |
|---|---|---|---|---|---|---|---|
| 1 (cold) | base | 5 | 17.13 [16.05-19.70] | 11.81 [11.06-13.17] | 29.94 [27.11-32.03] | 32.72 | 0.48 [0.45-0.51] |
| 1 (cold) | off | 2 | 19.65 [18.89-20.41] | 13.69 [13.12-14.26] | 33.34 [33.15-33.53] | 36.08 | 0.48 [0.46-0.49] |
| 1 (cold) | on | 5 | 19.65 [17.61-20.71] | 13.05 [12.72-13.50] | 32.53 [30.34-34.12] | 34.78 | **0.41** [0.39-0.43] |
| 2 (new seed + train_keys) | base | 5 | 9.58 [8.40-10.52] | 12.04 [11.02-12.47] | 21.33 [19.41-22.99] | 22.85 | 0.45 [0.40-0.49] |
| 2 (new seed + train_keys) | off | 2 | 11.19 [11.17-11.22] | 13.39 [13.22-13.56] | 24.58 [24.39-24.78] | 26.06 | 0.42 [0.42-0.43] |
| 2 (new seed + train_keys) | on | 5 | **2.63** [2.38-2.99] | **3.68** [3.29-4.04] | **6.29** [5.67-7.03] | **7.57** | 0.38 [0.35-0.41] |

- **Steady state:** on runs at 0.41 vs base 0.48 s/gen (-15%), with ranges that do not overlap. The off arm equals base (0.48), so the gain is P1a. E1 drops the duplicate center val eval for the adversarial weights; async dispatch also contributes. This is in line with P1a's 2.50 → 2.10 (-16%) at its larger config.
- **Phase-2 compile:** 21.3 s → 6.3 s (-70%). Most of the phase-2 programs are retrieved from the persistent cache: the base run wrote 167 cache entries and int 161. Base and off still recompile, because captured constants and the train_keys-dependent head vector change the HLO. This is P1a's E2/E2b effect ("phase-2 compile collapses to cache retrieval").
- **Phase-1 cold compile:** about +2.6 s (+9%) on int, and the off arm shows the same (+3.4 s). So the extra compile time comes from the L2-L4 inner-loop patches, not from P1a. P4 C7 (unroll) is the likely contributor, but this was not bisected. It is a one-time cost per program shape. With the persistent cache it is paid once per machine and shape.

### 3b. No persistent cache (in-process jit cache only)

- 5 rounds × {base, on, off}, interleaved. Load was 2 to 10 (heavily contended), so treat these as indicative only.
- Runner: `perf/ab_groups.sh`. Results: `perf/ab_groups.txt` and `perf/groups_*.json`.

| phase | arm | init+gen0 s, median | steady s/gen, median [min-max] |
|---|---|---|---|
| 1 | base | 35.3 | 1.17 [0.49-1.40] |
| 1 | off | 41.7 | 0.49 [0.47-0.81] |
| 1 | on | 36.9 | 0.51 [0.42-0.83] |
| 2 (new seed) | base | 22.4 | 0.63 [0.47-1.32] |
| 2 (new seed) | off | 32.9 | 1.01 [0.45-1.12] |
| 2 (new seed) | on | 34.2 | 0.65 [0.41-0.99] |

- Without the persistent cache, phase 2 gets no compile reuse in either tree. `cma_refine_groups` builds new jitted closures on every call, so the in-process cache misses. P1a's compile benefit needs `compilecache.enable()`, which is how production waves run.
- The base phase-2 median of 22.4 vs int 34 s is a load artifact. The base runs happened to land in lower-load windows (rounds 3 and 5). In round 5 (load 2-3), base, on and off were 22.4, 24.3 and 24.3 s.
- Steady-state numbers at load 6-10 are not usable. The quiet 3a numbers supersede them.

### Trajectory check

These are per-run CMA `hist` (center val per gen) and `best` values from the timing runs:
- on vs off are bitwise identical in every phase and run. P1a is exact.
- Each arm is deterministic across rounds.
- int vs base differs at isolated generations only:
  - phase 1: gen 2 differs by 5.25e-5; other gens by ≤3e-8 or 0.
  - phase 2 (persistent-cache run): gen 3 differs by 6.7e-5.
  - `best`: identical or ≤9e-8.
- This comes from the rounding-class L3 COLSCATTER, and it matches the discontinuous-greedy flip noted in BUILD.md item 2. It is a quality-side observation, not a perf issue. The values are tiny, but they are larger than the ≤6e-8 popfit bound that BUILD.md quotes for groups.

## Caveats

- The machine was shared and other jobs ramped up during the run. Only perf_gate rounds 1-3 and the persistent-cache groups runs (3a) were taken at low load (≤2.7). Everything else is noisy, which is why paired ratios and medians are reported.
- perf_gate tps is best-of-7 within each run, so it is already optimistic about noise. The paired ratio across rounds is the robust statistic.
- The groups config is tiny (pop 4, scen 1, K10, B8). At production shapes (pop 12-24, scen 3-6, K50), per-gen compute dominates more:
  - The P1a steady-state share should approach P1a's own -16%.
  - The phase-2 compile saving should scale with program count. P1a reported 105-239 s per wave.
- perf_counts is a static proxy with CPU fusion decisions, not a T4 measurement.
