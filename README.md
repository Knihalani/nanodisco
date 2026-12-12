# NanoDisco

Discovery machinery for learned reinforcement-learning update rules, optimized
for orders-of-magnitude cheaper discovery and deployment than DiscoRL while
producing more sample-efficient rules.

NanoDisco treats the update rule as a black-box learned object. Nothing in the
produced rule is hand-written; the pipeline shapes only the search space, the
discovery-time supervision, and the refinement pressure.

## Results summary (Tesla T4, single GPU)

| Metric | NanoDisco v4 | DiscoRL (Disco103) |
|---|---|---|
| Meta-rule parameters | 64,792 | 754,778 |
| Total deployment parameters (rule + policy) | 144k | 1.70M |
| Learner throughput (batch 64/512) | 245k/482k transitions/s | ~90–176k transitions/s |
| Catch: interactions to positive play | 15,872 (v3 artifact); 54–62k for v4, see report | ~600,000 |
| Catch: sustained greedy return | 0.88–1.0 | 0.81 |
| Exact regret, heldout stochastic MDPs @150 updates | 0.88 | REINFORCE baseline: 6.27 |
| Regret, concentrated high-dimensional inputs | 0.68–2.69 | n/a (see report) |
| MemoryChain-bsuite zero-shot (never trained on pixels) | ~25x DiscoRL (v3); v4 peaks higher but unstable, see report | 0.0025 |
| Pixel-env training wall time (250k interactions) | 6–55 seconds | 44+ minutes |
| Discovery cost | ~10 GPU-hours, one T4 | large-scale TPU meta-training |

The shipped artifact is `artifacts/nanodisco_rule_v4.pkl`: the KEY_EMA
centered-key rule from the round-4 hole-fix program.  See
`reports/nanodisco_report.html` for the full interactive report including
per-environment benchmark curves against the real Disco103 weights, exact-regret
validation, negative results, and the hole-by-hole improvement program.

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

art = load_artifact("artifacts/nanodisco_rule_v4.pkl")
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
