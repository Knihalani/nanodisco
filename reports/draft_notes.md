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
