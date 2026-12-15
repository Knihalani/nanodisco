# Backflip overnight — continuous NanoDisco vs PPO (2026-12-15)

## TL;DR (fill at end)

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

## Numbers (fill at end)

## Honest limitations

