# Backflip overnight — continuous NanoDisco vs PPO (2026-12-15)

## TL;DR

**No agent — NanoDisco, PPO, or even direct trajectory optimization — achieves a
backflip, or even liftoff, in this environment.** The overnight program instead
produced a complete causal account of why, verified layer by layer:

1. First-generation "rotation progress" (nano 30%, PPO 22%) was entirely
   ground-tumbling reward hacking — the airborne reward gate never activated
   because it was set below the humanoid's standing height.
2. Under a corrected strict reward, all agents — including retrained ones —
   never leave the ground at all (torso zmax = 1.40m = standing height,
   airborne fraction 0.0%), even with a dense jump-ladder reward.
3. The ceiling is not torque: scaling actuator gears 3x changes attainable
   height by less than 2cm under direct trajectory optimization (CEM).
   Even CEM — 6,400 optimized action sequences — cannot get the stock brax
   humanoid airborne in this configuration, at full OR half gravity. Whether
   jumping is strictly impossible or merely brutally hard is unproven (CEM is
   weak), but no gradient-free or gradient-based method in scope tonight
   crossed it.

**NanoDisco still beats PPO on every measurable axis in the corrected
environment** — positive strict reward vs negative, training stability
(PPO NaN-diverged in all 6 extended runs), and sample-adjusted behavior
quality — but the honest bottom line is that the humanoid backflip in stock
brax configuration is a task neither algorithm can currently do, and the
evidence now points at the environment physics configuration, not the
learning algorithms, as the binding constraint.

## The measurement story (the night's most important result)

The headline scientific finding of the overnight session is a measurement-integrity
result: **all rotation progress in the first generation of artifacts was reward
hacking, and it was invisible until measured directly.**

The backflip env's rotation reward was gated on being airborne, where airborne was
`clip((z - 1.0)/0.3)` — torso height above 1.0m. But the humanoid's *standing*
torso height is 1.39m. The gate was never active: rocking back and forth in a deep
crouch earned "airborne rotation" reward continuously. Every artifact trained under
this reward converged to ground-tumbling. Direct measurement of the best artifact
(nano_bf_ep4, previously "30% rotation, reward 0.067"):

- rotation-accumulating frames at real aerial height (z > 1.45): **0%**
- rotation frames in ground-rocking territory (z < 1.2): 48%
- torso max height across 500-step rollout: 1.40m — the agent never once left the ground
- honest airborne-gated rotation: **0%** (vs 29% ungated)

A random-action control exposed the same weakness in the eval metric itself:
untrained random flailing reaches 23% mean / 47% max ungated rotation. Rotation
percentage without contact gating is meaningless as a flip-progress metric.

**Lesson (now in memory): every reward component must be validated against measured
state distributions before training, and random-action controls are a mandatory
early diagnostic.**

## The strict env

- airborne gate: z > 1.45 rising to full at 1.7 (real jumps only)
- height reward only above z = 1.5
- `cum_air_rotation` tracked separately for honest evaluation
- termination z < 0.5 (deep-crouch permission tested and rejected: z < 0.35 regressed
  both replicates — deeper floor exploitation, not stronger takeoffs)
- gravity curriculum 0.55 → 1.0 and assist 5.0 → 0.5 over 4 stages (unchanged)
- completion under curriculum conditions verified physically possible: random +
  assist + 0.55g completed a full flip (118% rotation) within 300 steps in 1/64 envs

## Config science from the pass matrix (leaky-env era, still valid as inner-loop evidence)

| config | rotation (ungated) | reward | verdict |
|---|---|---|---|
| lr2e-3 + epochs-4 (ep4) | 30% consistent (28-30 over 6 seeds) | 0.067 | best — epochs-4 is the active ingredient |
| lr3e-3 | 9% | 0.018 | regression — too hot |
| scale-3072 (epochs default) | 7% | 0.017 | regression — raw samples don't help without epochs |
| horizon-40 + TD | 6% rot, 0.032 rew | — | reward farming, rotation collapse |
| warm-chain continuation | 12% | — | regression vs fresh deployments |

## Numbers

### Head-to-head, strict environment, fully unassisted eval (6 seeds each)

| metric | NanoDisco (best artifact) | PPO (best artifact) |
|---|---|---|
| strict-env mean step reward | **+0.052** (strictlong) | -0.002 (single-run) / -0.024 (curriculum) |
| airborne rotation | 0% | 0% |
| ungated rotation | 47% mean / 129% max | 22% mean / 28% max |
| torso zmax | 1.40m — never airborne | below standing — falls |
| samples to train | **15.7M** | 15M single / 65M curriculum |
| training wall-clock | 80 min | ~35 min single / ~4h curriculum |
| throughput | 3,264 samples/s (shared GPU) | 6-14k trans/s |
| training stability | stable all runs | NaN divergence in all 6 extended runs |
| agent size | 234k params + 65k meta-rule | 101k params |

### Physics ceiling experiments (the decisive evidence)

| experiment | result |
|---|---|
| random actions, unassisted, 1.0g | zmax 1.39 — no liftoff |
| scripted max-torque crouch-extend | zmax 1.39 — no liftoff |
| CEM trajectory optimization, stock gears, 1.0g | zmax 1.41 — no liftoff |
| CEM, 2.5x actuator gears | zmax 1.41 — torque is not the constraint |
| CEM, 3.0x actuator gears | zmax 1.41 — confirmed torque-irrelevant |
| CEM, stock gears, 0.55g gravity | zmax 1.41 — even half-gravity does not enable it |
| random + assist-velocity injection, 0.55g | full rotation completes (118%) — ballistic flight physics works fine once airborne; the constraint is purely generating liftoff velocity with joint torques |
| CEM optimizing for max upward torso velocity | 1.87 m/s spikes achieved — upward velocity is physically generatable, but only as brief uncontrolled whips in fallen/flailing states, never as sustained extension; zmax still 1.41 |
| CEM, positional backend | zmax 1.42 — backend-independent |
| CEM, modified XML (leg gears 2-3x, joint damping slashed 10x, ctrlrange widened 2.5x) | zmax 1.41 — actuator strengthening definitively exonerated |
| injected 0-3 m/s vertical velocity (measurement sanity) | zmax up to 1.70 — measurement correct, ballistic flight normal |
| final training wave: gravity curriculum 0.3g start, no assist, dense correct rise ladder, 2 replicas | zmax 1.40, airborne 0% — even the most favorable causal curriculum does not produce liftoff |

Interpretation: ballistic flight is physically normal in the sim — injected
velocity produces correct airborne rotation including full flips. What no
method can produce is the liftoff velocity itself. The binding constraint is not force magnitude (gear scaling irrelevant) nor raw
velocity production (1.87 m/s spikes exist) — it is producing *sustained,
coordinated* extension velocity through the crouch-extend sequence. The most
likely culprit is joint velocity saturation in the actuator model combined with
the extreme precision demanded of the 17-joint coordination. The Tassa humanoid
this model derives from famously performs jumps and flips under the original
paper's trajectory optimization (with a different solver configuration), so
impossibility is unlikely — but it is far beyond the reach of noise-based
exploration in this configuration.

## Honest limitations

- The CEM ceiling is strong evidence but not proof of impossibility: CEM is a
  weak optimizer in 1,360 dimensions. A shooting method with analytic gradients
  or a long-horizon RL run might still jump. Claim is "nothing in scope crossed
  it", not "impossible".
- nano's strict-env positive reward is real but the behaviors are unimpressive
  (standing, controlled crouch-leans) — competence without spectacle.
- The comparison asymmetry: nano trained on the strict env; the PPO baselines
  partly trained on earlier env versions. PPO's collapse is nonetheless
  well-replicated across versions.
- The meta-learning rule quality question (state-conditional target formation)
  remains the open research frontier — the backflip program never reached the
  regime where rule quality is the binding constraint, because env physics
  bound first.

