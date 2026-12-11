# NanoDisco final artifact notes (2026-12-11)

## Shipped artifact
`artifacts/nanodisco_rule_v1.pkl` — packaged from `/tmp/cma_v29strict_rule.pkl` (best_rule).
memconfig: fp32, 512 slots, value_dim 64. Agents: default (h64), h128, catch.

## Discovery path of the final rule
1. oracle bootstrap chain (broad finite-MDP mixture, warm-started)
2. cma_v27catch: blackbox polish, mixed det/stoch/noisy MDPs + catch K80 (120 gens, 2696s)
3. cma_v28long: strict long-horizon catch K200 polish (50 gens, 1374s)
4. cma_v29strict: strict min-over-late-checkpoints anti-collapse polish (45 gens, 1234s)

## Validation of shipped artifact (3 seeds x 32 lanes unless noted)
- det modal 3.26-3.77 vs PG 9.7 vs nolearn 14.2 (eval noise +-0.3-0.5)
- stoch modal 1.42-1.53 vs PG 7.12
- noisy modal 1.76-1.91 vs PG 7.15
- K300: det 3.91 (stable), stoch 1.32 (improving), noisy 1.18 (improving)
- sparse transfer 0.97-1.16 vs nolearn 2.42-2.84
- variable actions zero-shot A2-A8: modal 0.35-3.2 vs nolearn 3.0-11.7
- catch (disco upstream env, strictest): positive greedy by 15k interactions, stable 0.81 by 31k;
  DiscoRL Disco103 needs ~600k for positive, 742k for 0.59 — ~20x sample-efficiency ratio

## Negative results
- bf16/256 memory compression costs 0.5-1.0 modal regret even after full re-polish (v30):
  memory precision/capacity is a genuine quality constraint, not a free knob
- warm deep oracle bootstrap (v31 experiment, killed): pi_ce plateaus at 1.14 — blackbox polish
  deliberately moves rules away from oracle-regression solutions; objectives are misaligned
- broadened sparse-inclusive polish mixture (v32): statistically indistinguishable from v29 —
  head-only CMA polish has converged; further quality needs deeper machinery changes
- rule capacity is not the bottleneck (v28 big-rule NaN); residual ~25% regret gap is
  inner-optimization/deployment-dynamics limited

## Throughput (T4, fp32/512 shipping config)
- B64: 240k trans/s; B512: 436k; B2048: 454k (541MB)
- DiscoRL learner: B64 136k; B512 176k; B2048 180k trans/s

## Post-v1 diagnosis wave (2026-12-11 morning)
- oracle-BC ceiling: same agent/optimizer/deployment loop with exact oracle targets reaches
  regret 0.65 @K150 (4.44 @K50) vs shipped rule ~3.3 — inner dynamics support far better;
  the residual gap is causal-inference/target quality, NOT optimization
- multi-step inner regression (2/4 Adam micro-steps per rollout, same interactions): neutral-to-worse
  (det 4.55/3.58 vs 3.17) — target-tracking lag is not the bottleneck; extra steps amplify
  non-stationary-target oscillation. Negative result.
- y/z regression channels: enabling post-hoc badly hurts (det 3.8->8.4) — dormant channels carry
  drifted noise; using them requires full re-polish. Open question, not currently justified.
- inner_lr_multiplier is a learned 3.86x — significant; deployment harnesses must apply it
  (an early repro without it showed no learning)
- architecture review: ptr advance skips one slot per write round (+1) — negligible capacity loss;
  mass writes are constant 1.0 (no evidential gating) — write_gate machinery now added as an
  optional backward-compatible extension for the next polish wave

## Wave 2 findings (2026-12-11 late morning)
- MEMORY CAPACITY IS A BINDING CONSTRAINT — same v1 rule, zero retraining, just wider slots:
  det s256 3.96 / s512 3.37 / s1024 2.39 / s2048 2.34; stoch 2.05/1.30/1.22/1.12.
  FIFO eviction + key collisions were costing ~30% regret on det. slots 1024 is the sweet spot
  (2048 marginal quality gain but steep throughput cost: B64 171k B512 212k vs 240k/436k at 512;
  1024 costs only ~15-20% throughput)
- v33 heterogeneous breadth training (93 gens, 5 shape groups x 6 families, rotating):
  beats v1 in 19/30 validation cells; normalised regret v1 0.325 -> v33 0.296 (pg 0.785);
  fitness improved monotonically -0.6046 -> -0.5877 without plateau (breadth gives headroom
  that narrow polish had exhausted)
- breadth training did not hurt narrow performance: base16/det 3.10 vs 3.16 (within noise),
  noisy improved 1.93 -> 1.50
- v33-best at slots-1024 scores -0.537 on the broad mixture BEFORE any further polish
  (vs -0.604 at slots-512) — capacity effect transfers to the training distribution itself

## v2 final phase (Dec 11)
- v37 = v34 (breadth+slots1024+write-gate) + catch-only strict long-horizon polish (K150, no anchors — anchor rotation was noise-chasing in wave4).
- v2 packaged from v37: narrow regression det 2.28 / stoch 1.24 / noisy 1.47 (slots-1024, 2 seeds) — MDP quality fully retained through catch polish.
- Catch 3 seeds: first positive 15.9k/23.5k/31.2k interactions, final 0.88/0.88/0.88 (one run hit 1.00). Comparable to v1 catch competence.
- Breadth validation 30 cells: normalized 0.260 vs v34 0.251 — slight breadth cost, within single-seed noise. Beats PG 2-3.9x in all 6 families.
- Wave3 (catch-in-mixture) negative result: mixing catch as 1/6 of joint fitness trades MDP quality for half-fixed catch. Wave4 (catchfocus + anchors) noise-chased rotation (eliteval flat). Lesson: catch needs focused strict pressure alone.

## Pixel benchmark phase (Dec 11 PM)
- wave6 (K150 horizon-matched breadth polish) killed at gen~15: marginal gains, GPU needed for benchmark. Horizon mismatch hypothesis untested — noted as open question.
- wave7 (pixel-inclusive strict polish, freeway/breakout/asterix mixture, K100, warm v2): NEGATIVE — fitness flat over 40 gens, deployment validation worse everywhere (det 2.75 vs 2.28, noisy 2.04 vs 1.47, catch final 0.53 vs 0.88). Discarded. Pixel-era discovery cost scaling is the blocker: fitness signal needs long inner horizons (pixel learning shows at 64k+ interactions) making blackbox polish expensive, and head-subspace polish can't restructure input scaling enough.
- fp16 memory retrieval validation: bit-identical quality (stoch 1.23 both) — fp16 tensor-core path is quality-neutral, ship it.
- horizon-40 deployment ablation: worse than h20 (freeway collapses) — memory horizon mismatch hypothesis dead; h20 correct.
- SpaceInvaders-MinAtar caveat: always-fire degenerate policy scores 0.165 reward/step — probe saturates; learning visible only above that floor.
- Disco103 harness: ~90-110 trans/s solo regardless of parallelism — python-loop-bound at num_envs=2 geometry. vs NanoDisco pixel deployment ~20-28k trans/s.
