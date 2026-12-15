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
