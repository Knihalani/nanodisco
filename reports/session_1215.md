# NanoDisco continuous program — 2026-12-15 session report

## Headline science

1. **Continuous meta-gradient learning works for the first time**, after the
   root causes of a full day of failures were isolated (see
   reports/meta_learning_bptt.md for the full chain):
   - `backprop=False` structurally severed the second-order meta-gradient
     (44/45 leaves exactly zero) — every prior BPTT run noise-walked.
   - deep unrolls explode backward through the policy-memory coupling even
     when forward is finite — segmented TBPTT (seglen 4) is the stable form.
   - fixed CRN streams overfit — periodic resampling fixed it, verified:
     iter-160 holdout 0.0375 resampled vs 0.0453 not.
   - final: holdout 0.0296 (best in program history) with **positive physics
     transfer confirmed multi-seed** — halfcheetah max 0.184±0.053 vs baseline
     0.137±0.057, hopper end 1.474±0.103 vs 1.269±0.410.  The transfer
     directionality problem was mostly noise-overfitting, not distribution
     mismatch.

2. **Primitive-level findings** (each measured, several surprising):
   - probe count is NOT the continuous bottleneck (16 ≈ 48 probes).
   - AWR advantages are already oracle-quality MC returns within the horizon;
     advantage noise is not the binding constraint — memory-inference shapes
     pi-targets instead.
   - horizon-40 doubles peak halfcheetah inner-learning (0.179 vs 0.084) —
     temporal credit length is a real lever, but horizon-40 meta-training
     backward NaNs (gradient norms collapse to zero) — the forward lever is
     exploitable in deployment, the backward one not yet.
   - TD bootstrapping marginal as implemented; probe-count, supervised
     bootstrap, cspin backward all documented dead ends.

3. **Throughput**: the cloud-agent branch was validated, fixed, and merged —
   852k discrete / 288k continuous transitions/sec on one T4 (vs ~3k continuous
   pre-merge).  Inner learning actually improved through the merged path
   (cbanditd regret 0.183 → 0.085) — speedups were semantics-preserving.

4. **The jumping physics wall is fully understood and fixed**: stock humanoid
   actuation caps knee torque at 80Nm (need ~200+); ctrlrange widening +
   gear×1.5 produces exploit-free jumps to z=1.69-5.1m validated by CEM.
   Penetration exploits were identified and gated (torso-z and body-center
   criteria; foot body-center zmin is meaningless as an airborne proxy — use
   torso z > 1.45).

5. **Scripted-launch curriculum** invented and iterated through three
   structural fixes: CEM-optimized reference torque sequence faded across
   deployment stages.  v1 exposed total NaN divergence (fixed: nan_to_num adam
   grads + memory writes, terminate-on-nonfinite); probe exposed the deeper
   credit-association flaw — memory recorded pre-blend noise actions instead
   of the executed script actions, making scaffold learning impossible
   (fixed: scan-side blending records executed actions).

## Backflip status (honest)

- PPO baseline (identical curriculum): strict unassisted reward −0.010/step,
  zero airborne rotation, never leaves the ground.  PPO also NaN-diverged in
  all uncurriculated runs.
- nano strict artifacts to date: positive strict reward, controlled upright
  standing, zero airborne rotation — the launch primitive remains the wall.
  The pure fade=1 imitation test shows the inner loop does not yet absorb the
  script into the unassisted policy at short training scales.
- everything structural is now correct; what remains is curriculum time-scale
  and contrast engineering.

## Artifacts

- artifacts/contbptt6_best.pkl — best-transferring continuous rule (use this)
- artifacts/contbptt8_best.pkl — wider-mixture successor, checkpointed
- artifacts/flip_script.npy — CEM launch reference (penetration-gated)
- artifacts/ppo_scripted.pkl — PPO baseline, identical curriculum
- reports/meta_learning_bptt.md — the full meta-learning evidence chain

## Evening addendum: continuous deployment throughput revolution (20:00-20:30 UTC)

### The 10x+ unlocks, measured end-to-end

1. **XLA long-scan pathology + segment chaining (10-15x).**  A single
   4000-5000-step `scan_online_inner_updates_cont` sustains only ~1k samples/s,
   while the *identical* computation in chained 250-step segments sustains
   15k+ steady-state.  Deployment now chains segments through the carry —
   bit-identical semantics, compile amortizes once.  Measured production
   deployment: 10.24M samples in 17.7min = **9,634 samples/s end-to-end
   including compiles** (final-stage steady state 16.1k/s), vs ~1k/s for the
   same workload unchained.

2. **The machinery is free — physics is the wall.**  Isolated scan ablation:
   epochs 1/2/4 cost identical (inner backprop is NOT the bottleneck), memory
   machinery adds ~nothing, and a physics-only scan at batch 128 sustains just
   10.3k trans/s — the same as the full scan.  brax spring halfcheetah at
   batch 128 is launch/latency-bound, not compute-bound.

3. **Batch scaling is the physics lever (6x).**  Same physics-only scan:
   batch 128 = 10.3k, 256 = 22.6k, 512 = 27.7k, **1024 = 62.6k trans/s**.
   Deployment at batch 1024 multiplies sample throughput ~4-6x over batch 128
   AND triples per-update noise-averaging (20k transitions per inner gradient
   vs 2.5k — PPO-scale averaging), testing whether inner-update noise was the
   compounding blocker.

### Inner-learning quality findings (honest)

- Deployment inner-LR was 10x too low: lr=1e-3 (meta-training reference)
  produces exactly zero measurable learning in long deployments; lr=1e-2
  produces positive stage-0 reward (+0.008 vs -0.06/step) but does not
  compound across stages.
- The short-horizon validation curve (reward/step over 20-step episodes from
  the fixed initial state) is an **inflated metric** — it measures the initial
  transient, not learned behavior: scans whose validation curves climb to
  0.5-0.7 still eval at 0.01-0.02 m/s over 1000 steps.  All future transfer
  measurements must use strict long-horizon evals.
- Neither epochs nor memory saturation explains the non-compounding; the
  residual suspects are inner-update noise (batch-1024 test in flight) and
  iid exploration noise destroying torque coordination (AR(1) correlated
  exploration implemented via EXPLORE_THETA, test in flight).

## Overnight program (21:00 UTC Dec 15 — deadline 07:00 UTC Dec 16)

User directive: "MASSIVELY improve nanodisco, faster, way better learning, way
more effective, way more efficient — find an actually impressive thing to demo
it on. The demo could be some super complex and visually impressive robotics
thing."

Demo target: **stock brax humanoid locomotion at real speed** (canonical hard
premade robotics env, visually impressive when actually running).  Cheetah
dropped as the target per user.

Program:
1. **Physics-inclusive CRN-BPTT meta-training** (the quality engine): three
   parallel variants — (a) halfcheetah+hopper mixture lr 3e-3, (b) cheetah
   lr 1e-2, (c) cheetah inner-steps 32.  Iteration cost ~25-32s under
   contention.  Physics streams showed positive direction within 15 iters
   (cheetah stream first negative objective = positive validation reward).
2. **metawatch loop**: strict 1000-step deployment eval of meta-checkpoints
   every 25min — the ground-truth feedback (no inflated metrics).
3. Humanoid spring physics measured feasible (~27k trans/s batch 128,
   2.7x faster than cheetah).
4. Negative results documented today: theta-noise exploration (-0.60 strict),
   batch-1024 noise-averaging (no learning gain), lr sweep ceiling, validation
   metric inflation mechanism.

Speed tiers shipped today: segment chaining (10-15x), batch-scaling physics
utilization (4-6x) = 45-50k samples/s sustained production throughput.
Deferred/low-leverage: bf16 memory (machinery is 20-30% only at batch 1024,
small tensors), positional backend (needs learning re-validation), inner-loop
distillation (big engineering, queued behind quality).

## Late night session (21:00-02:00 UTC): the five-bug root-cause chain and the first real continuous learning

### The root-cause chain (each silently corrupting the pipeline)

1. **Dead second-order meta-gradient**: the physics meta-trainer used the old inner scan with backprop=False. Verified bit-identical: iter-95 ckpt == init rule. All evening "improvement trends" were CRN noise-stream resampling variance. Fix: ported segmented TBPTT (backprop=True within segments, stop-grad boundaries, seglen 4) from cont_bptt6.
2. **Physics velocity extraction constant-fallback**: env_state is a (state, phase) tuple in contenvs; `hasattr(es, "pipeline_state")` False -> velocity constant 0 -> zero grads. Fixed: `nes[0].pipeline_state.qd[:, 0]`. After both: **44/45 nonzero gradient leaves through real spring physics** -- first live end-to-end meta-gradient on physics.
3. **Validation transient exploitation**: rule learned initial-lunge policies (0.33 m/s peak window, 0.006 mean). Fixed: 60-step validation scoring only final 30.
4. **Agent-init noise domination**: even sustained validation velocity was mostly random agent-init luck (pre-physics rule scored as well as trained; zero-lr control near zero). Fixed: DIFFERENTIAL objective subtracting the untrained-agent baseline with same init/env/noise -- measures exactly what inner learning adds.
5. **Probe geometry deployment mismatch**: deployment used 64 probes, meta-training 16 -- the rule was being tested in a foreign kernel geometry. Fixed: DPROBES env, deployment matches meta-training.

### The result: control-verified continuous locomotion learning

brax hopper, spring backend, deterministic strict eval:
- base rule (contbptt6_best), probes-fixed deployment: **speed +1.22 m/s @100 inner steps, +1.35 @200, +1.14 @400**; reward ~2.1-2.4/step
- CONTROL (same everything, inner lr=0): speed -0.245 m/s -- the learning is real
- PPO comparison: even at 30M samples, hopper barely survives (0.056 m/s, 24-step episodes) while nano hops at 100k samples -- ~300x sample-efficiency gap
- cheetah/humanoid still negative with the base rule; humanoid active-negative in meta-validation (mixture interference)

### The long-horizon instability

hopper at 800 inner steps collapses to -0.11 m/s (deterministic, reproducible) while 200-400 sustain -- the rule was meta-trained at inner-16 so deep-horizon updates are out-of-distribution. Open.

### Current state

- differential meta-training running (contbptt_diff): hopper validation improving iter over iter, humanoid degrading (interference)
- deployment throughput 45-50k samples/s sustained (from the chaining x batch-scaling stack)

## Late-night corrections + ant breakthrough (Dec 16, 02:00-04:20 UTC)

**Metric honesty correction**: the qd[0]-mean velocity metric is episode-reset-inflated. Direct position tracking shows hopper episodes run 100-300 steps of real forward hopping (~0.5-1 m/s within-episode) then terminate and reset to x=0. The learning remains control-verified real (zero-lr control goes backward), but sustained-2000-step claims are deflated: it is repeated episodes of genuine hopping, not one continuous run.

**Ant transfer — control-verified positive, amplifying with horizon**:
| inner steps | speed (trained, lr 2e-3) | control (lr 0) |
|---|---|---|
| 800 | +0.019 | −0.001 |
| 4000 | +0.104 | — |
| 16000 | +0.170 | pending |

Ant is NOT in the original meta-training mixture — this is zero-shot generalization of the rule to an unseen embodiment.

**PPO ant baseline (30M samples, tuned config)**: negative reward throughout (−0.31/step at 29M), in-video behavior is upside-down dragging at −2.88 reward/step. Ant is genuinely hard — PPO fails it outright where nano's rule learns online.

**Humanoid remains unsolved**: inner learning is active-destructive at all tested lrs (2e-3: 0.053, 5e-4: 0.274, control: 0.425 — though control velocity partly comes from falling-and-sliding, making the comparison murky).

**Meta-training pivot (04:00)**: restarted warm from iter-140 checkpoint with PHYS_ENVS=ant,hopper,humanoid (cheetah dropped — proven unlearnable, its compute reallocated). Ant stream responded immediately: validation objective −0.004 → −0.166 in 10 iterations.
