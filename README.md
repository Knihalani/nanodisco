# NanoDisco

Discovery machinery for learned reinforcement-learning update rules, optimized
for orders-of-magnitude cheaper discovery and deployment than DiscoRL while
producing more sample-efficient rules.

NanoDisco treats the update rule as a black-box learned object. Nothing in the
produced rule is hand-written; the pipeline shapes only the search space, the
discovery-time supervision, and the refinement pressure.

## Results summary (Tesla T4, single GPU)

| Metric | NanoDisco | DiscoRL (Disco103) |
|---|---|---|
| Meta-rule parameters | 64,755 | 754,778 |
| Total deployment parameters (rule + policy) | 144k | 1.70M |
| Learner throughput (batch 2048) | 454k transitions/s | does not fit in 15 GB |
| Episodic memory footprint | 64.6 KB/lane (bf16) | n/a (parametric only) |
| Discovery cost | ~1.5 GPU-hours | large-scale TPU meta-training |
| Modal regret, heldout stochastic MDPs @150 updates (6 seeds) | 1.45 | REINFORCE baseline: 6.73 |

## Layout

- `nanodisco/rule_episodic.py` — the canonical rule architecture: circular
  episodic slot memory, hierarchical state×time×action keys, approximate
  nearest-neighbor attention retrieval, input-conditioned affine reverse-time
  credit accumulator, factorized multiplicative readouts, per-action invariant
  scoring. The shipped artifact uses fp32/512-slot memory; bf16 compression was
measured to cost quality even after re-polish and is documented as a negative
result.
- `nanodisco/agent.py` — compact recurrent policy network the rule trains.
- `nanodisco/meta_train.py` — fully fused on-device scan-based inner training
  loops (vector-valued validation, no host round trips).
- `nanodisco/mdps.py` — procedural finite-MDP distributions (deterministic,
  stochastic, reward-noisy, sparse) with exact closed-form optimal-value
  computation for validation.
- `nanodisco/mdp_validate.py` — exact regret metrics: zero-hidden soft/hard
  regret and true greedy modal episodic regret.
- `nanodisco/discovery/` — the discovery pipeline (see its README):
  oracle bootstrap, black-box CMA refinement, evaluation, benchmarks, packaging.
- `nanodisco/deploy.py` — production runtime: load a packaged artifact, build a
  jittable inner trainer for your environment dynamics.

## Quickstart: deploying a discovered rule

```python
import jax, jax.numpy as jnp
from nanodisco.deploy import load_artifact, make_inner_trainer

art = load_artifact("artifacts/nanodisco_rule_v1.pkl")
trainer = make_inner_trainer(
    art, env_step, num_actions=4,
    memory_overrides={"slots": 256, "storage_dtype": jnp.bfloat16},
)
# trainer(batch, horizon, inner_steps, initial_state, initial_obs, rngs)
```

The same rule weights drive agents of any hidden size and any discrete action
count (action-invariant per-action scoring, validated zero-shot for A=2–8).

## Quickstart: discovering a new rule

```python
from nanodisco.discovery import oracle_bootstrap, blackbox_cma, evaluate
# see nanodisco/discovery/README.md and cli.py
```

## Design principles

1. The produced algorithms are discovered, not written — the machinery is the
   product.
2. Deployment-faithful fitness: black-box refinement measures exactly what
   deployment does (causal inner loop, no backprop through time cheating).
3. Privileged information is legitimate at discovery time only: exact oracle
   action-values supervise the bootstrap, but the shipped rule is causal.
4. Memory and width are costs: narrow tensors, low-precision storage, and
   per-lane footprints are first-class optimization targets.
