# R19: headroom map. Where does the gap between the best shipped rule and the ceiling live?

Rules analysed: `artifacts/nanodisco_rule_v11exp.pkl` (best on balance) and `nanodisco_rule_v10.pkl` (= T5, best on arcade).
v8r was pooled in as a third member of the same "artifact class": README says the differences among the three are below seed noise.
Most of this is analysis of existing data. One small, niced CPU top-up was run, about 10 min in total. Scripts and raw outputs are in
`/tmp/claude-0/s/156561199782/scratchpad/arch/R19/`:
- `lanes.py`: per-lane exact modal regret curves to K600 for v11exp and v10, on fval_v4 cells with the same seeds and agents.
- `catchcurve.py`: v11exp nano-catch to 614k interactions, 4 seeds.
- `bench_decomp.py`: decomposition of the finalbench data.
- `lane_decomp.py`: decomposition of the MDP lanes.
- `lane_exclusive.json`: the exclusive a/b/c/d partition for the MDP cells.

## Method
- **Gap.** For each axis, gap = C − final, where C is the best demonstrated sustained level:
  - the known optimum when some learner reaches it (Catch 0.11, MemoryChain 0.165, MDP regret 0);
  - otherwise the Disco103 or best-nano level.
  - Where the true optimum lies above everything observed, the extra gap is listed separately as d/e.
- **Buckets (exclusive shares of the mean gap).**
  - **a, speed:** still improving at the end of the budget. Measured as the curve gain over the last quarter. The share of the K150
    fitness-horizon gap that closes by K600 is also given.
  - **b, reliability:** per-seed or per-lane outcome is bimodal and the run never reaches the good mode. The gap carried by those
    failures is counted here, and p is the probability of converging.
  - **c, stability:** the run reaches the good mode and then loses it. On MDP lanes this is measured as late-window churn,
    final − min(smoothed regret over K300-600). That is a best-iterate upper bound.
  - **d, asymptote:** every seed sits on a consistent suboptimal plateau.
  - **d0, capability absent:** nothing learns at all.
  - **e, transfer:** the MDP side is fine and the perception side is poor.
- **Data sources.**
  - Bench envs: `bench/finalbench_{t5full,v11exp,v8r,v7base,v8s5,v9,onfinal}.json`, `bench/v10_multiseed.json`, `bench/v8r_multiseed.json`.
  - Long runs: `logs/{v11longrun,longcompare,interpsweep,v10longrun,seedasym,onset}.log`.
  - Older-artifact 8-seed curves: `bench/pixel_ms_*.json`.
  - References: `bench/disco103_*.json`, `bench/full_benchmark_master.json`.
  - Oracle-BC: `logs/oracle_keyema.log`, `logs/k600*.log`.

## Headroom table (shares of the mean gap; n = runs)

| axis (evidence) | gap vs C | p(conv) | a speed | b reliab. | c stability | d asymptote | d0/e | notes |
|---|---|---|---|---|---|---|---|---|
| MDP std det K600 (R19 lanes, 3 env seeds × 32 lanes; v10 is the same) | 1.82 regret (init 13.3; oracle-BC 0.65 @K150) | lane p_opt 0.04 | 0.02 (0.07 at K150) | 0.23 (8% of lanes never learn) | ≤0.24 churn | **0.50** | 0 | Lanes are unimodal and broad. The mean is flat from K150 to K600, so there is no systematic inversion. About one third of the absolute regret is also present with oracle targets (inner-learner floor). |
| MDP std stoch (96 lanes) | 0.66 | 0.20 | 0.08 (**0.31 at K150**) | 0 | ≤0.33 | **0.59** | 0 | Speed matters only at the K150 fitness horizon. |
| MDP std noisy (96 lanes) | 0.75 | 0.18 | 0.00 (**0.28 at K150**) | 0 | ≤0.34 | **0.66** | 0 | |
| hidim det (72 lanes) | 4.57 (env seed 2.7 vs 5.5-6.0) | 0.00 | 0 (0.11) | **0.55** (28% of lanes never learn) | ≤0.16 | 0.28 | 0 | Bimodal at lane level, from key collapse under concentrated observations. |
| hidim stoch (24 lanes) | 0.57 | 0.25 | 0 | 0 | **≤0.54** | 0.46 | 0 | |
| needle chains 6/8 (`logs/chain_t5.log`, `chain_v6.log`) | 10.7-12 regret vs dense 0.8 | 0 | 0 | 0 | 0 | 0 | **d0 1.0** | No learning signal (hole 6). |
| nano-catch, fval harness (R19 run, 4 seeds, 614k; ceiling 1.0) | 0.59 at end | 0.25-0.5 | 0.05 (**~0.35 at the 154k fval horizon**) | **0.42** (seed 2 never learns) | 0.17 (seed 0: 0.61 then 0.21) | 0.36 (max 0.75; v2 reached 0.88-1.0) | 0 | The fval single points 0.156/0.281 are noisy samples of these curves. |
| Catch-bsuite (10 lineage runs) | 0.020 (C 0.11) | 0.7 | 0 | 0.48 (mode 0.0614, seed 2 in both v10 and v8r) | **0.52** (peak 0.11, then drop) | 0 | 0 | nano ≫ Disco103 final. |
| MemoryChain (longruns, 12 runs over 3 artifacts plus interp t=.3/.7) | 0.08-0.12 | 0.25-0.5 | 0 | 0.32-0.48 (seed 3 never reaches it) | **0.52-0.68** (seed 0 reaches then loses) | 0 | 0 | 100% of the gap comes from failed seeds. Collapse is absorbing (R7). |
| UmbrellaChain (10 runs) | 0.032 (C 0.0537) | 0.4 (v11exp 2/2) | 0 | **0.63** | 0.37 | +extra d vs opt ≈0.09 | 0 | |
| SpaceInvaders (10 runs; longcompare; 8-seed old) | 0.13 | 0.11-0.25 | 0 | **0.67-0.75** | 0.25-0.33 | 0 | 0 | The probe saturates at 0.165 (always fire), so success means "keeps firing". |
| Breakout (10 runs; C = Disco peak 0.0775) | 0.044 | 0 | 0 | 0.05 | **0.45** (peaks 0.07 not held) | **0.50** (good mode 0.043-0.056) | 0 | The only arcade env with a true plateau deficit. |
| Freeway (6 runs; 14 over 7 artifacts; 8-seed old) | 0.009 (C 0.0125) | 0.33-0.36 | ~0.1 (late onset 150-224k in old s6) | **0.65-0.75** | 0.20 | 0.05 | (opt ~0.025: Disco shares this asymptote) | Seed 1 is 0 for 7/7 artifacts. |
| MNISTBandit (6 runs) | 1.58 vs opt +0.9 | 0 | ~0.1 (still rising) | 0 | 0 | 0 | **e 0.9** | nano reaches −0.68, Disco −0.79. Only ~7% of the random→optimum range is captured. |
| Exploration: DeepSea, MountainCar, Acrobot, FourRooms | full | 0 | 0 | 0 | 0 | 0 | **d0 1.0** | Disco103 also ≈0 (Acrobot −0.9887 is an occasional solve). |
| Uninformative: Asterix, Seaquest, SimpleBandit, CartPole, DiscountingChain | – | – | – | – | – | – | – | See the list below. |

The five uninformative envs:
- Asterix and Seaquest: random ≥ every learner. Seaquest is also unregistered in gymnax (R6).
- SimpleBandit: the arms are re-permuted every 1-step episode, so the optimum is 0.5 = random.
- CartPole: the per-step reward is always 1, so the metric is saturated.
- DiscountingChain: the whole range is 0.0102-0.011 and is fixed by seed.

That is 5 of 17 bench envs (30%) that cannot rank rules.

## Equal-weight aggregate over the 15 informative axes

| scope | a speed | b reliability | c stability | d asymptote | d0 capability absent | e transfer |
|---|---|---|---|---|---|---|
| all | 0.02 | 0.28 | 0.28 | 0.23 | 0.13 | 0.06 |
| MDP / fitness axes | 0.02 | 0.13 | 0.27 | 0.42 | 0.17 | 0 |
| deploy bench axes | 0.03 | 0.37 | 0.29 | 0.10 | 0.11 | 0.10 |

Ranking of dominant failure modes:
1. **Seed-level unreliability, b + c together: 56% overall and 66% on the bench.** These two are really one phenomenon, a bimodal outcome per run.
2. **Asymptote / target quality: 42% of the MDP regret.**
3. Capability absence: exploration and sparse credit.
4. Perception transfer (MNIST).
5. **Speed is last: ~2-3% at the deployment horizon.**

## Key findings
1. **Speed is not where the gap lives.**
   - nano plateaus within 16-64k of a 256k budget on every bench env.
   - MDP mean regret is flat from K150 to K600 (det 1.95 → 1.82; v10 1.85 → 1.72).
   - Speed matters only *inside the discovery fitness window*: K150 stoch/noisy regret is still 28-31% above its K600 value, and nano-catch at the 154k fval point is ~35% below its 614k level.
   - So the fitness rewards fast-early rules (a Goodhart risk), but faster learning would barely move the shipped outcome.
2. **Pixel transfer is mostly NOT the pixel problem.** When a pixel seed succeeds, it matches Disco103: Freeway 0.009-0.012 vs 0.0125, and SpaceInvaders 0.165. Pixel gaps are b/c. Breakout's plateau and MNIST are the exceptions.
3. **Outcomes are seed-coupled, not rule-coupled.** At finalbench seeds 0/1 over 7 artifacts:
   - Freeway seed 1 fails 7/7.
   - SpaceInvaders seed 0 fails 7/7.
   - MemoryChain seeds 1-2 always converge and seeds 0/3 never do, across v10, v11exp, interp t=.3/.5/.7 and v8r.
   - Catch-bsuite seed 2 sticks at 0.0614 in both v10 and v8r.

   p measured on 2-4 fixed seeds therefore measures seed luck, which is correlated across artifacts. This is consistent with R3's lineage audit and with D's sample-size law, n = 15.7 p(1-p)(Δ/δ)², which gives 63 seeds per arm at p = 0.5.
4. **On MDP axes the gap is a broad, unimodal suboptimal plateau, not collapse.**
   - Lanes rarely reach the exact optimum (p_opt 0.04-0.25).
   - Strict collapse accounts for ≤5% of the gap.
   - Late churn is ≤24-34%, and is only capturable by best-iterate or averaging.
   - Oracle-BC with the same agent reaches 0.65 at K150 versus about 1.9, so roughly two thirds of the det regret is target quality the rule controls, and one third is the inner-learner floor.
   - hidim det is the exception: 28% of lanes never learn, carrying 55% of the gap.

## Implications for the lever families
- **Throughput (kernels, inner-loop tps): 1.0-1.05x on the outcome directly.** Its value is only instrumental:
  - more fresh seeds, to measure and select on p;
  - longer horizons, so that c becomes visible (catch needs ≥600k, MemoryChain 100-500k).

  Rank throughput levers by "fresh seed × horizon per GPU-h", not by tps. Do not use speed to shorten K: K150 is already speed-contaminated.
- **Reliability and selection (b + c, the largest share)** are what can move the bench:
  - seed-randomized, tail-aware multi-seed fitness with fresh agent-init and env-stream (D1-A, A5-P6);
  - a fresh-seed CRN acceptance gate (R3);
  - hold or long-horizon stability terms (D1-B/D);
  - deploy-time best-of-N, but only for early-decided bimodal envs: MemoryChain ×1.9 (R7); null or harmful on MDPs and Catch.
  - Validation must move to ≥16-64 fresh seeds per arm. 2-seed finalbench rows cannot rank artifacts.
- **Objective / target quality (d)** owns the MDP fitness axes, which are the axes discovery optimizes:
  - direction-fidelity or oracle-ceiling work (critics' oracle decomposition);
  - best-iterate or policy averaging, whose upper bound is ≤25-35% of MDP regret, as a cheap test.
  - Neither throughput nor selection reaches this share.
- **Capability absence (d0: exploration, needle chains) and MNIST (e):** no current lever family has any signal (the unified wave and nov_gain failed). New mechanisms are needed, and benchmark weight on these axes should not drive throughput decisions.
- **Benchmark hygiene:**
  - drop or fix the 5 uninformative envs (30% of bench wall time);
  - fix the Seaquest registration.

## Caveats
- MDP top-up: 3 env seeds per cell. hidim stoch has 1 seed and v10 stoch has 1 seed.
- Bench envs have 2-4 seeds per artifact. Pooling across v10/v11exp/v8r reuses the same seed indices, so the samples are not independent.
- c on MDPs is a min-of-noisy-window upper bound.
- C for arcade envs is Disco103 at 250k from n = 1, which is undertrained, and true optima are higher.
- The nano-catch ceiling of 1.0 is the optimum; v2-era rules reached 0.88-1.0, so part of its d is lineage regression (the axis trade).
- The share weights are equal per axis, which is a choice. Under MDP-fitness weighting, asymptote dominates.
