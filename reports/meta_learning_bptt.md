# Continuous meta-learning: the BPTT breakthrough and what it established

## Summary

After a full day in which black-box discovery plateaued and every gradient-based
attempt noise-walked, the continuous meta-learning problem was cracked on
2026-12-15 with **segmented truncated BPTT over live targets on fixed CRN noise
streams**, then materially improved with periodic stream resampling.  Final
artifacts measurably improve physics inner-learning zero-shot — the first
meta-learned continuous rule improvements that transfer, in the program's
history.

## The three structural root causes (each measured, not guessed)

1. **backprop=False severs the meta-gradient.**  The inner loss stop-gradients
   the rule-produced targets (pi/y/z).  With targets frozen, the only way the
   rule affects the validation loss is through direct memory modulation — the
   second-order path (rule → targets → inner SGD update → validated policy)
   carries no gradient.  Measured: 44 of 45 rule-parameter leaves received
   *exactly zero* gradient; only the inner-LR scale was nonzero.  This alone
   explains the entire history of "BPTT noise-walking".

2. **Deep unrolls explode backward even when the forward pass is finite.**
   Full backprop through >8-10 inner steps NaN-contaminates the memory-write
   chain leaves (tens of thousands of nonfinite entries).  The coupled
   policy-memory-dynamics system has Jacobian products that grow
   superlinearly; gradient sanitization then zeroes everything, producing the
   exactly-constant training curves observed.

3. **Fixed CRN streams overfit.**  With common random numbers (needed for
   low-variance selection), the rule learns stream-specific noise: train loss
   0.018 while holdout stalls at 0.032-0.039 and late-training holdout
   *degrades* — textbook overfitting, observable as train/holdout divergence.

## The working design (bench/cont_bptt4.py, cont_bptt6.py)

- inner segments of `seglen` steps with full intra-segment gradient flow;
  all carries stop-gradiented at segment boundaries (segmented TBPTT);
  `jax.checkpoint` wrapping for memory.
- `backprop=True`: targets are live — the second-order path exists.
- CRN: fixed noise streams per scenario for selection fidelity, **resampled
  every 60 iterations** (bptt6) — trains against noise-in-general rather than
  specific noise.
- gradient norm clipping + nan_to_num sanitization.

## Results

| artifact | train | holdout | halfcheetah max/end (3 seeds) | hopper end |
|---|---|---|---|---|
| baseline (contbptt_final) | — | 0.075 | 0.137±0.057 / 0.128 | 1.269±0.410 |
| bptt4 (no resampling) | 0.018 | 0.0315 best, degrades late | degraded hopper 1.23 | — |
| **bptt6 (resampled)** | 0.024 | **0.0296** | **0.184±0.053 / 0.144** | **1.474±0.103** |

Key validations of the design decisions:
- bptt4 at iter 160: holdout 0.0453; bptt6 at iter 160: holdout 0.0375 —
  resampling directly improved generalization at fixed compute.
- bptt4-best transferred negatively (hopper degraded 1.63→1.23);
  bptt6-best transfers positively across both physics tasks — the
  directionality problem is substantially fixed by anti-overfitting, meaning
  much of what looked like task-distribution mismatch was actually noise
  overfitting.
- horizon-40 validation roughly doubles peak halfcheetah inner-learning
  (0.179 vs 0.084) but horizon-40 meta-training backward is NaN-limited
  (gradient norms collapse to zero through the longer chains) — the temporal
  credit lever is real but the backward machinery can't yet exploit it.

## Negative results (documented dead ends, each measured)

- probe count is not the physics bottleneck: 48 probes ≈ 16 probes on
  halfcheetah validation (0.130 vs 0.125 max) — the AWR continuous-regression
  path already bypasses quantization; advantage inference quality is the
  binding constraint, not action-space coverage.
- TD bootstrapping through the memory-critic channel is marginal as
  implemented: td_weight 0.5 gives 0.149 vs 0.145 baseline max; pure TD (1.0)
  degrades.  The linear tanh-inversion approximation and probe-averaged V(s)
  are suspects but the lever is small regardless.
- supervised target-formation bootstrap (privileged exact probe values):
  converges in-distribution (loss 1.43→1.11) and does not transfer downstream.
- cspin (rotation-control procedural family) NaNs in backward even at depth 1 —
  not from dynamics stiffness (raw rollout gradients are finite and small even
  chained 4x) but from the policy-memory-environment coupling; unresolved.
