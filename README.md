# NanoDisco

Discovery machinery for learned reinforcement-learning update rules — a
reimplementation and extension of the ideas in DeepMind's DiscoRL, optimized
for orders-of-magnitude cheaper discovery and deployment while producing
comparable or more sample-efficient rules.

NanoDisco treats the update rule as a black-box learned object. Nothing in the
produced rule is hand-written; the pipeline shapes only the search space, the
discovery-time supervision, and the refinement pressure.

## What this is

- **A meta-learned update rule** (`artifacts/`): a fixed set of ~65k parameters
  that, given only environment interaction, trains a recurrent policy from
  scratch — zero-shot, no gradients or algorithm code at deployment time.
- **The discovery pipeline** (`nanodisco/discovery/`): oracle bootstrap +
  black-box/gradient refinement machinery that produces the rule, runnable on a
  single GPU in hours rather than TPU-scale meta-training.
- **Discrete and continuous action support**: discrete agents via per-action
  invariant scoring (any action count, zero-shot A=2–8); continuous agents via
  the probe-action architecture (`nanodisco/rule_cont.py`).

## Continuous control — control-verified online learning (Dec 16)

First control-verified continuous-control learning in program history, on
stock brax physics, no reward shaping or curriculum:

- **hopper**: zero-shot rule learns hopping online in 0.5M samples — 1.26 m/s
  control-verified (zero-inner-lr control drifts backward at −0.25) — vs PPO
  at 30M samples falling in ~24 steps. 59x sample efficiency.
- **ant**: upright quadruped walking learned online in 2M samples — zero-shot
  transfer (ant never in the meta-training mixture) — vs PPO at 30M samples
  upside-down dragging at negative reward.
- continuous deployment throughput: 45-50k samples/s sustained on one T4
  (45-50x improvement: XLA scan-chaining + physics batch utilization).
- physics-inclusive meta-training with live second-order gradients at 70-95s/iter.

See `reports/final_1216.md` for the full evidence chain, the five root-cause
bugs that were silently corrupting the pipeline, and honest negative results.

## Headline results (Tesla T4, single GPU)

Zero-shot NanoDisco vs Disco103 (DeepMind's artifact) in DeepMind's own harness,
17 environments: wall-clock 50–675x faster everywhere; quality splits the suite
with NanoDisco dominant on memory/structured envs (MemoryChain sustained
perfect play = 66x DiscoRL's best) and behind on some Atari-class games.

| Metric | NanoDisco | DiscoRL (Disco103) |
|---|---|---|
| Meta-rule parameters | 64,792 | 754,778 |
| Catch: interactions to positive play | ~16–62k | ~600,000 |
| MemoryChain-bsuite zero-shot | 0.165 sustained (perfect) | 0.0025 |
| Pixel-env training wall time (250k interactions) | 6–55 seconds | 44+ minutes |
| Discovery cost | ~10 GPU-hours, one T4 | large-scale TPU meta-training |

Continuous-control throughput (brax halfcheetah, segment-chained deployment):
**45k samples/s sustained end-to-end** at batch 1024 on one T4 — see
`reports/session_1215.md` for the measurement chain (XLA long-scan pathology,
physics batch-utilization scaling). Continuous-control *quality* is the active
research frontier: the meta-learned rule does not yet produce locomotion-grade
inner learning, and physics-inclusive meta-training is the in-flight attack —
the honest negative results and evidence are documented in the same report.

## Quickstart: deploying a discovered rule

```python
import jax.numpy as jnp
from nanodisco.deploy import load_artifact, make_inner_trainer

art = load_artifact("artifacts/nanodisco_rule_v4.pkl")
trainer = make_inner_trainer(
    art, env_step, num_actions=4,
    memory_overrides={"slots": 256, "storage_dtype": jnp.bfloat16},
)
# trainer(batch, horizon, inner_steps, initial_state, initial_obs, rngs)
```

## Quickstart: continuous deployment

```bash
python bench/cont_deploy.py halfcheetah artifacts/contbptt6_best.pkl out.pkl 2000 512
# PPO baseline: python bench/ppo_clean.py halfcheetah 6000000
# eval: python bench/cont_eval.py <artifact> nano|ppo
# video: python bench/cont_video.py <artifact> out.mp4 600 nano|ppo
```

## Quickstart: discovering a new rule

```python
from nanodisco.discovery import oracle_bootstrap, blackbox_cma, evaluate
# see nanodisco/discovery/README.md and cli.py
```

## Layout

- `nanodisco/rule_episodic.py` — canonical discrete rule: circular episodic
  slot memory, hierarchical state×time×action keys, approximate nearest-neighbor
  attention retrieval, factorized multiplicative readouts.
- `nanodisco/rule_cont.py` / `agent_cont.py` / `cont_train.py` — continuous
  probe-action rule, Gaussian policy agent, fused inner training scan.
- `nanodisco/agent.py` — compact recurrent policy the rule trains.
- `nanodisco/meta_train.py` — fused on-device scan-based inner training loops.
- `nanodisco/mdps.py` / `contmdps.py` — procedural validation MDP distributions
  with exact closed-form optimal values.
- `nanodisco/discovery/` — discovery pipeline (oracle bootstrap, black-box CMA,
  evaluation, packaging).
- `nanodisco/deploy.py` — production runtime.
- `bench/` — deployment, evaluation, video, and throughput harnesses.
- `reports/` — the full research log: benchmark evidence, negative results,
  mechanism analyses, session-by-session findings.

## Design principles

1. The produced algorithms are discovered, not written — the machinery is the
   product.
2. Deployment-faithful fitness: black-box refinement measures exactly what
   deployment does (causal inner loop, no backprop-through-time cheating).
3. Privileged information is legitimate at discovery time only.
4. Memory and width are costs: narrow tensors, low-precision storage, and
   per-lane footprints are first-class optimization targets.
