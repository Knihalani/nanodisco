# P1a exact generation engine (session_01YBqayaTYegZVAeVRg4vQzy)
- E1 adv-weights dedupe (reuse center_fg) + E2 jit-ARGUMENT consts (base rule, agents, rm, P/Pc/core0 as args instead of closures; small consts <=1KB were embedded in HLO -> cache misses) + E2b superset head vector (phases with different train_keys share programs) + one host sync per eval (async dispatch of all terms).
- E3 batch_val_evals (center+elite as pop-2 call): bitwise on CPU but rounding-class nominally; default OFF; T4 check needed.
- BITWISE IDENTICAL CMA trajectories (3x2 phases, 12 gens, second process, core_subspace, pixel path, blackbox_cma). perf_gate quality PASS.
- CPU steady-state s/gen: orig 2.50 -> new 2.10 (-16%), +E3 1.94 (-22%). T4 expect ~4-6% from E1.
- Compile: phase-2 (new seed+train_keys) 12 misses/44.8s -> 8 hits+1 miss/3.0s. Real waves: phase-2 compile 105-239 s collapses to cache retrieval.
- Risks: E2 removes const-folding (bitwise on CPU), async dispatch memory (check peak on T4), superset assumes HEAD_KEY float32.
- Patch: patches/P1a/patch.diff (transcribed; verify git apply --check). Recommend: COMMIT (exact) with exact_engine default on, E3 off.
