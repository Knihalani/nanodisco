# Continuous NanoDisco — state of the program (2026-12-14)

## Verified positive results
1. **Probe-action architecture works end-to-end**: continuous Gaussian policy + meta-learned probe actions feeding the exact per-action memory machinery of discrete NanoDisco. Loss form literally unchanged after the catkl finding (see 3).
2. **Inner-training pipeline mechanically correct**: oracle probe targets drive monotonic learning (cbanditd regret 0.154 → 0.069 in ~24 inner steps).
3. **Categorical KL is the correct continuous loss** — measured decisively against weighted regression (plateaus at 0.082 due to convex-combination centralization) and mixture-NLL (variance-channel corruption). Oracle catkl curve converges to 0.02.
4. **Mechanism proof-of-life with fully learned targets**: cbanditd regret 0.192 → 0.159 sustained (first non-oracle inner learning in the continuous program), after grounding + z/y zeroing.
5. **Grounded reward channel**: write channel 0 = tanh(reward) by construction; grounded retrieval path into pi with meta-learned gain. Doubled target correlation instantly; the discrete program needed many discovery waves for the same capability.
6. **BPTT meta-bootstrap machinery works** on continuous (unlike discrete): real gradients, 1-2 s/iter.
7. Physics throughput: positional backend 95k trans/s batch-512 (6x mjx); end-to-end inner loop ~11-12.8k trans/s.

## Root causes established (each measured, not hypothesized)
1. **Impossible-task confound**: cbanditd/cbandit shipped with zeroed observation codes — no per-instance information ever enters the agent; impossible for any weight-sharing inner learner. Fixed; this invalidated several early experiments.
2. **Empty-memory backward degeneracy**: retrieval over empty memory produces inf×0 NaN in backward, poisoning whole unrolled chains. Gradient sanitization masks it wrongly (zeros exactly the write-path gradients that need training). Correct fix: warm memory outside the tape.
3. **Neutralization trap**: post-inner-regret meta-objectives have a degenerate optimum — suppress inner updates rather than improve targets. Training loss descending while validation degrades is the signature.
4. **z/y auxiliary channel interference**: untrained z/y targets corrupt shared representations; must be zeroed until trained.
5. **Random-projection key geometry is NOT the target-quality bottleneck** — raw action geometry measures the same ~0.5 corr ceiling.

## Open bottleneck (the frontier)
**State-conditional target formation**. Bandit-case probe values reach corr ~0.5 and produce weak learning; state-dependent tasks (ctrack/cmemory, and by extension all robotics) need state-conditional value inference — joint state×action coverage within inner-training data budgets is sparse, and kernel regression degrades. cbanditd learns; ctrack/cmemory still degrade (0.18 → 0.4+).

## Infrastructure built
- `nanodisco/agent_cont.py` probe agent; `rule_cont.py` continuous rule (grounded, catkl, NaN-safe retrieval); `cont_train.py` inner scan; `contmdps.py` procedural continuous tasks (fixed, oracle-exposed); `contenvs.py` Brax adapter; `backflip_env.py` custom humanoid backflip task.
- `bench/cont_bptt.py` differentiable meta-bootstrap; `bench/cont_sup.py` supervised target-formation bootstrap; `bench/cont_validate.py` multi-seed validation battery; `bench/ppo_clean.py` reference baseline.

## Next steps in priority order
1. State-conditional value inference: either retrieval conditioning improvements (state-key sharpening, per-state normalization) or bootstrap-aware targets (z-channel training once perception is stable).
2. Integrated BPTT with all fixes (running).
3. HalfCheetah transfer validation.
4. Scale slots/coverage; meta-learned initial agent params (MAML-style — the init is a meta-parameter, currently random).
