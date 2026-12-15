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

## Night session 2026-12-14/15 — structural fixes and measurements

### Kill-shot found and fixed: probe geometry in high-dimensional action spaces
Measured arithmetic: in 17-dim action space, fixed random probes sit at expected
distance ~3.4 from any executed action (E[d^2] = 2*act_dim/3).  With the
meta-learned kernel bandwidth (tau ~ e^-1.2 ~ 0.3) the kernel weights are
exp(-(3.4/0.3)^2) ~ e^-128 = **literally zero** — no credit could flow from
memory to policy at all.  Control measurement confirmed the consequence:
deployed agents after 7.9M samples of inner training were indistinguishable
from random init (reward 0.010 fresh-init vs -0.003 "trained"; rotation 0% vs 4%).

**Fix: probes centered on the (detached) policy mean** — memory now evaluates
values in the exact region of action space the policy visits, turning probe
contrast into a local value-gradient estimate around actual behavior.  Kernel
weights become healthy (~0.64).  Result on the first fixed deployment:
consistent learned rotation behavior 31% of a full flip across all eval seeds
(vs 4% before, 0% init) — the first real evidence of inner learning on the
17-dof humanoid.  The meta-learning machinery carries; this was never a loss
problem, it was a geometry problem.

### Input saturation fix: soft clipping
`obs/(1+|obs|)` at agent input restored state-dependence (mu batch-std 0.016 ->
0.10+) without any normalization state inside the scan.

### Reward-structure arithmetic (demo env)
Measured flaw: alive-farming (0.05/step indefinitely, ~25/episode) dominated the
one-shot completion bonus (3.0), so agents learned to farm safety.  Rebalanced:
rotation 1.0/rad airborne, completion 12, alive 0.02 — flips dominate farming.
Second measured flaw: rotation reward paid only when airborne, but angular
momentum is decided during the leg drive on the ground — the causal actions
earned nothing.  Added liftoff-momentum bonus at the ground->air transition
(0.6*pitch_vel + 0.2*vertical_vel clipped).

### PPO stability (final resolution)
NaN recurrence root-caused to physics explosions propagating through rewards/obs;
mitigated with nan_to_num shielding in the rollout + treating non-finite as
termination.  Also fixed a critical correctness bug: the rollout returned the
INPUT env state, so PPO re-trained on the same initial 32 steps forever —
the env never advanced.  Post-fix: stable training to 15M+ steps.

## Overnight addendum (2026-12-15): the reward-hacking measurement cascade

The backflip program's overnight results inverted the meaning of every earlier
rotation number. Sequence of measurements, in order:

1. **The airborne gate never worked.** `airborne = clip((z-1.0)/0.3)` with a humanoid
   whose standing torso z is 1.39. Every rotation artifact of the first generation
   was ground-tumbling. Best artifact (ep4, "30% rotation"): zero frames at real
   aerial height across full rollouts; honest airborne rotation 0%.
2. **The rotation metric itself is meaningless ungated**: random unassisted actions
   reach 23% mean / 47% max rotation. Random + assist + 0.55g completes full flips
   (118%) — verifying both that completion is physically possible and that the
   metric cannot distinguish it from noise.
3. **Config science survived the inversion** because it compared within the leaky
   regime: DEPOCHS=4 is the active ingredient (30% vs 9%/7% for lr3e-3/scale
   variants); raw samples don't substitute; warm-chain continuation regresses.
4. **The strict env** (airborne z>1.45, height z>1.5, air-rotation tracked
   separately) eliminated tumbling reward — and revealed the deeper problem:
   agents trained under it *never leave the ground at all* (zmax = 1.40 =
   standing height, airborne-fraction 0.0%). The reward ladder had no first rung:
   jumping requires a crouch that every active reward punishes, and the assist
   mechanism (reset-time velocity injection) delivers rotation experience the
   agent never caused — credit assignment cannot consolidate force production
   the agent didn't perform.
5. **PPO baselines, honest numbers**: single-run PPO 22% ungated rotation / 0%
   airborne / negative strict reward; 4-stage curriculum PPO (65M steps, gravity
   annealing included) collapses entirely unassisted — negative reward, ~0%
   rotation, replicating stage-wise curriculum non-transfer.

The final training wave uses a dense causal ladder (rise reward on positive
vertical velocity + height-above-standing from the first millimeter) and a pure
gravity curriculum with assist injection removed entirely.
