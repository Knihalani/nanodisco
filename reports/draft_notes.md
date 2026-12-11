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
