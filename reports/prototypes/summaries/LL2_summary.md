# LL2 summary (discrete inner loop low-level; session_01YBqayZTLyem9uRnxNzmdLE) — received 22:09 UTC
All proposed winners EXACT (bitwise: perf_gate discrete, eval_discovered det/stoch/noisy B64K40x2 + B32K150x3, cont fingerprint, eval_pg, CMA-style curve).
perf_gate --quality-only PASS on final tree.
T4-proxy kernels/step: perf_gate discrete 1057 -> 795.5 (-24.7%); eval stoch B64 1072 -> 810 (-24.4%); cont cbandit 1757->1717, cmemory 2066->2026.
CPU: eval_pg 1.4x (robust); eval_discovered +4..+10%; perf_gate discrete NEUTRAL (no claim).

| # | item | class | CPU | proxy | verdict |
|---|---|---|---|---|---|
| C2 | env RNG hoist: mdps.step -> step_noise/step_given_noise, mdps.Stepper(env); _rollout_then_grad vmaps T steps' noise pre-scan; reward noise PRE-SCALED (FMA 1-ulp otherwise) | exact | eval stoch +9% | -7.2% kernels | WIN |
| C1 | validation hoist: make_zero_hidden_regret_soft_hard, make_modal_returns, agent.cell_zero_state | exact | eval +6..11% | -10 kernels/-11% bytes per val call | WIN |
| C3 | GRU-bwd broadcast multiply (B,3,H) | exact | neutral | -2.0% gate, cont -40 | WIN small |
| C7 | ND_ROLLOUT_UNROLL=4 default; ND_GRU_BWD_UNROLL=1 default (T4 A/B =4) | exact | noise | -17.2% gate | WIN |
| C10a | eval_pg inline lax.cond validation + hoisted gumbels | exact | 1.4x | -4.3% | WIN |
| C12 | drivers use Stepper + hoisted validation (blackbox_cma/groups/catchfocus, discovery/bench, oracle_bootstrap) | exact | (C1+C2) | (C2) | WIN mechanical |
| C8 | x-side policy logits ride gru_x GEMM | rounding (1.4e-3 abs) | - | -1.9% | optional |
| C10b | eval_pg fast path | chaotic | not faster | -55% kernels | NOT counted |
| C4,C6,C9,C11,C3b, chunked validation, q_tables cache, det index | | | | | NEG/skip |

Commit order: P1 C2 (mdps, meta_train, discovery/evaluate, bench/perf_gate env_step->Stepper) -> P2 C1 (agent, mdp_validate, evaluate) -> P3 C3 (agent) -> P4 C7 -> P5 C10a (evaluate; needs P1) -> P6 C12 (needs P1,P2) -> OPT C8.
Caveats: compile of eval program maybe +5-15%; C2 needs Stepper at call site; CPU noise +-15-25%.
Conflicts: C12 touches blackbox_groups.py/blackbox_cma.py -> rebase vs P1a and LL6 C/D.
