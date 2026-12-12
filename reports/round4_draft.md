# Round 4: deep hole-fixes (draft notes — numbers pending wave completion)

## Hole inventory and status

### Hole 1: memory-key measure concentration (ROOT-CAUSED round 3, quantified + fixed round 4)
- Quantified in controlled exact-regret experiment: identical MDPs, only observation geometry differs.
  v3 regret on concentrated-observation cells vs standard cells: det 4.17 vs 1.94 (2.2x), stoch 3.27 vs 0.95 (3.4x), noisy 1.80 vs 1.1 (1.6x).
- Mechanism verified in actual deployment: key pairwise cosine 0.775 uncentered vs 0.137 batch-centered (healthy standard baseline 0.22).
- Zero-shot cost on healthy geometry before adaptation: stoch K150 0.94 -> 1.00 (small degradation from batch-noise subtraction; discovery training compensates).
- Deep fix: batch-statistics centering inside key pathway + highdim concentrated-observation procedural groups in discovery mixture. Nothing game-specific: embeddings freshly random per instance.
- Post-wave validation: PENDING

### Hole 2: oracle-inference gap
- Iterative readout machinery verified: random-subspace CMA (48 coeffs), behavior-neutral z=0 start.
- COST measured: ITER_READS=2 throughput roughly halves (retrieval-dominated step). Quality-per-compute verdict depends on wave outcome.
- qrefine shaping wave running; transfer-then-polish plan.

### Hole 3: MDP/catch capacity frontier — open, awaiting holes 1+2 resolution
### Hole 4: pixel discovery cost — open research problem
### Hole 5: seed variance off-distribution — expected downstream of 1+2

## Mechanism notes
- batch-centering valid when batch elements share environment structure (true in pixel deployment and controlled in generator); batch-1 single-instance online learning cannot center — narrow hole, documented; final inference policies don't use memory so impact limited to learning phase.
- ptr advance off-by-one audited: benign (coprime cycle covers all slots).
- hidden state resets on terminal verified present.
- common random numbers in discovery fitness verified present.
