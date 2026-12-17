# The transient-learning ceiling — a day of measurement-honest negative results (2026-12-17)

## TL;DR

Five independent experiments, each designed to break past the quality ceiling of
NanoDisco's continuous-control learning, all returned negative with strong evidence.
Taken together they establish a coherent picture: **the meta-learned update rule's
inner learning is transient-useful (first ~1-2M samples) then actively harmful, and
no meta-training method implementable at single-GPU scale can see past the noise
that contact-physics chaos injects into every learning signal.** This is plausibly
the fundamental reason DiscoRL-class results required datacenter compute.

## The five experiments

### 1. Deep-validation meta-training — translation-negative (the strongest result)

Hypothesis: validation-deployment mismatch comes from validation measuring only
~32 inner steps while deployment needs thousands. Fix: validate in the deployment
regime (inner 64-96) with truncated backward (stop-grad lead-in, backprop only
through final 24 steps — cost stays feasible).

Result: machinery verified correct (gradients healthy, validation regime-correct at
init: base rule loss −0.36 at depth-64 vs −0.11 shallow — shallow validation was
*hiding* real learning capacity). Meta-training produced strong validation signal
(hopper −1.17). **Then the artifact deployed backward: −0.57 m/s where the
untrained base rule deploys +0.85 m/s in identical protocol.** Validation gains
actively anti-correlate with deployment even when validation is deep. The mismatch
is structural, not a depth artifact: backprop-through-physics cannot represent
deployment-length behavior at any feasible depth.

### 2. Blackbox evolution on deployment-length fitness — noise-verified negative

Hypothesis: kill the mismatch by construction — fitness IS the deployment outcome.
Built: 7-dim scalar perturbation space (the rule's control scalars: lr_scale,
kernel_tau, assoc_decay/temp, ground_gain, dirscale, contrast_dir), antithetic ES,
fitness = hopper+ant post-600-inner-step velocity, fixed CRN seeds, parallel evals.

Result: gen-0 variants showed apparent 2x fitness improvement (1.567 vs baseline
0.822). **Fresh-seed verification destroyed it: variant 0.93 vs base 1.19 on seed 3.**
Small parameter perturbations chaotically diverge contact-rich trajectories; the
fitness differences are real under the fixed seed but are chaos noise, not
generalizable improvement. Honest blackbox needs noise-averaged fitness — costs
multiply past feasibility at this scale.

### 3. Continued-training quality refinement — negative (the demo-relevant one)

Hypothesis: the crude gaits refine with more samples. Warm-started the validated
2M-sample ant (0.57 m/s) and continued deployment 15M more samples at the validated
config. **Result: degraded — 0.36 m/s, agent falls over in segments.** Learning
past the transient window actively harms behavior. Longer training is not the fix.

### 4. Adaptation to changed physics — negative

Hypothesis: even if asymptotic quality is capped, fast re-adaptation is the unique
meta-learning wow (crippled-leg ant — PPO fundamentally cannot adapt online).
Warm-started the trained ant in a crippled-leg env (one leg's actuators at 10%
strength) with inner learning continuing. **Result: adapted agent 0.05 m/s vs
unadapted original 0.41 m/s in the same crippled env.** Inner learning degraded
rather than adapted — consistent with the instability ceiling.

### 5b. EMA noise-filtering of inner params — negative

Hypothesis: if degradation is zero-mean noise-drift in inner Adam, an exponential
moving average of inner params should filter noise and preserve the good transient
behavior. Tested: staged continuation deployment (12x250 inner steps) with per-stage
snapshots. Results: original 0.633, live-final 0.410, ema-decay-0.5 0.422,
ema-0.75 0.331, ema-0.9 0.279 — and a non-monotonic intermediate collapse
(snap-2 at 500 steps: 0.115). EMA does not rescue (0.422 vs 0.410 = noise), and the
collapse-then-partial-recovery pattern shows the dynamics are structured chaos,
not simple diffusive noise. The instability is not filterable by averaging.

### 5. Zero-shot transfer to mjx Go1 quadruped — negative

Hypothesis: locomotion-class transfer to a visually impressive embodiment (the
mujoco_playground robot dog — sample-viable at 3-6k trans/s, unlike manipulation).
Deployment learned (reward machinery ran) but the deployed artifact falls over
immediately in eval rollouts (done-fraction 0.90, velocity ~0). Note: a dispatch
bug initially sent this deployment to the leap hand — fixed and documented.

## The coherent picture

Everything converges on one mechanism: contact-rich chaotic physics amplifies tiny
differences into trajectory-scale noise. This corrupts every signal at affordable
sample sizes: meta-gradients (backprop), fitness comparisons (blackbox), and the
inner learning itself (long-horizon degradation). The inner rule's transient
success comes from its first ~1-2M samples where the learning signal dominates;
past that, noise accumulation wins.

## What this means for the program

- The validated transient results (hopper 0.2M-sample online-learned hopping,
  control-verified, PPO-incomparable at 30M) are real and stand.
- Quality does not improve with more samples under the current rule — the ceiling
  is architectural/statistical, not computational-in-the-small.
- Plausible paths out (untested, scoped):
  a. Stability-constrained inner learning (architectural redesign) — the
     transient-then-degrade signature suggests the update rule needs an explicit
     stability mechanism, not better meta-training of the same form.
  b. Compute scale: the blackbox noise problem dies with parallelism — 100+
     parallel evals average out chaos. This is what DiscoRL-scale compute buys.
  c. Low-lr sustained deployment — TESTED since first writing: continuing the
     trained ant 15M more samples at lr 5e-4 degrades LESS than at lr 2e-3
     (0.435 vs 0.36 m/s) but still degrades below the 0.57 starting point.
     Learning rate modulates the erosion rate but does not create sustained
     improvement — the instability is intrinsic to continued inner learning,
     not just a too-hot lr.

## Process lessons (validated this session)

- Truth-test everything: bit-compare params after N meta-iterations before
  believing any trend (the NaN-poison bug hid behind plausible-looking noise).
- Fixed-seed comparisons in chaotic systems are noise exploitation waiting to
  happen — verify on fresh seeds before believing any improvement.
- The compile tax (10-45min per config change for second-order graphs) dominates
  iteration cost; scan-over-segments restructure helps but doesn't cure it.
- Video evidence must be inspected frame-by-frame by the evaluator, not trusted
  from metrics: the "looks like doing nothing" criticism was partly real behavior
  weakness and partly invisible-at-30px rendering.
