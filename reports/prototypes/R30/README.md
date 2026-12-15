# R30: certainty-equivalent planning over inferred states (`ND_CE_PLAN`)

**What.** Applied on this branch as an opt-in flag, default off.

The rule computes a stationary CE-Q* entirely inside `apply_rule`, with no environment information:
1. Online leader clustering of each lane's EMA-centred `agent_out["key"]`: 64 slots, open a new slot when cos < 0.9.
2. Per-lane transition counts and mean rewards over those slots.
3. 20 sweeps of discounted value iteration (γ = 0.99).

It then adds `ce_alpha · standardize_a(Q)` to `pi` (`ce_alpha` comes from `params["ce_alpha"]`, else env `ND_CE_ALPHA`, default 3.0 since R31).

**Flags.**
- `ND_CE_PLAN` (default 0)
- `ND_CE_SLOTS` (64)
- `ND_CE_THETA` (0.9)
- `ND_CE_H`: 0 = stationary; >0 = time-indexed horizon
- `ND_CE_SWEEPS` (20)

The CE memory is created only when `initial_memory(..., ce_num_actions=A, ce_desc_dim=D)` is passed. Existing call sites do not pass these, so with the flag on they are also unchanged until a caller opts in.

**Files.**
- `R30.diff`: the sender's patch, against f59f1e7's parent lineage (sha f0bb9026…). It does **not** apply to the INT tree: hunks 1, 2 and 4 fail.
- `R30_on_INT.diff`: the hand-port that was applied (+88/−2 in `nanodisco/rule_episodic.py`).
- `r30_repro.py`: run `ND_CE_PLAN=0|1 python r30_repro.py TREE ALPHA GROUP NSCEN K` to reproduce the table below.

**Coordinator verification (CPU, this tree).**
- Flag off: `check_cma_bitwise` sha f7e45a77 (== INT defaults); `perf_gate --quality-only` PASS.
- Flag on, α = 0: bitwise-identical regret to flag off.
- Fresh agents, K150, 3 scenarios; held-out final modal regret:

| group | off | CE α=3 | ratio |
|---|---|---|---|
| base16 | 1.032 | 0.540 | ×0.52 |
| hidim | 1.860 | 1.097 | ×0.59 |

**Agent results (larger runs).**
- α = 3 regret ratios: base16 ×0.47, hidim ×0.33, fewact ×0.20, K300 base16 ×0.36, manyact ×0.63, biglong ×0.61 (det only).
- Inferred-state CE is statistically indistinguishable from true-state-id CE.
- Aggregations that *merge* states destroy the gain. That is why over-provisioned slots with a high θ are used.
- Cost: +2.4% FLOPs of retrieval; CPU wall time ×1.00–1.21 per inner step.

**Not yet tested.**
- pixel/catch/noisy observations;
- stochastic biglong at α=3 (≈0 gain);
- CMA co-adaptation of `ce_alpha` with the rest of the rule;
- T4 latency at B24–256.

**Class.** Semantic (flag-gated): a rule-architecture change, not a throughput item.
