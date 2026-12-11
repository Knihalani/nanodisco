# NanoDisco discovery pipeline

The discovery machinery treats the update rule as a black-box learned object.
No part of the produced rule is hand-written: the pipeline only shapes the
search space, supervision, and refinement pressure.

## Stages

1. **Privileged oracle bootstrap** (`oracle_bootstrap.py`): on procedurally
   generated finite MDPs the exact optimal action-values are computable, so the
   causal episodic-memory rule is distilled to write/retrieve normalized action
   advantages and orient its policy targets toward them. Oracle values are a
   discovery-time teacher only; the deployed rule is causal and oracle-free.
   Cost: ~4.5 minutes on a single T4.

2. **Black-box refinement** (`blackbox_cma.py`): CMA-ES over a small head of the
   rule (output projections, inverse temperatures, memory decay, per-input-group
   scales), optimizing deployment-faithful fitness: exact optimal-policy regret
   of the inner-learned agent across rotating procedural MDP distributions.
   No gradient through long inner loops; the inner loop is entirely on-GPU.

3. **Evaluation** (`evaluate.py`): heldout exact regret curves (zero-hidden
   soft/hard + true greedy modal episodic regret) across deterministic,
   stochastic, and reward-noisy distributions, against tuned REINFORCE and
   no-learning baselines.

4. **Benchmarks** (`bench.py`): fused rollout+update throughput, memory
   footprint per lane, rule/agent parameter counts.
