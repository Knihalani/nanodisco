# Humanoid + HalfCheetah Sprint Demo Evidence — 2026-12-15 evening

## The humanoid standing trap (measured, both algorithms)

Stock brax humanoid reward: 5.0/step alive bonus + 1.25 x forward velocity - 0.1 ctrl.
At feasible training scales BOTH algorithms converge to the standing-still local optimum:

- NanoDisco zero-shot deployment (contbptt6 rule): stage-0/1 checkpoint evals — reward ~5.0-5.4/step
  but speed 0.1-0.35 m/s, continuous-rollout segments flat (no in-context improvement visible
  at 7.5M samples). Behavior: standing, occasional falls.
- Custom PPO (multiple hyperparameter variants across 60M+ total samples): deterministic eval
  at 16.4M steps — episode reward 99 (21 steps then fall), speed 0.02 m/s. Training reward
  flat at 0.47 (scaled) for the entire run. Never escaped the trap.
- brax reference PPO: unrunnable in this stack — brax 0.14.2 is unmaintained and its pmap
  usage is incompatible with the installed jax (fixed one crash in _unpmap, hit a deeper one
  in training_epoch). Reference literature values: escaping the trap takes 30-100M+ samples
  even for correct implementations.

Physics throughput measurements (contended T4): generalized humanoid 5.1-7.6k trans/s,
mjx humanoid 1.25k trans/s — humanoid is ~10x more expensive than small-env physics in
either backend, which is why scale is so costly.

## Halfcheetah pivot rationale

Reward is pure forward velocity minus control cost — no alive-bonus trap. The most-cited
continuous-control benchmark. NanoDisco has validated positive zero-shot transfer there
(contbptt6 rule: peak inner validation 0.184 vs 0.137 baseline rule, multi-seed).

## Results

(filled as artifacts land)
