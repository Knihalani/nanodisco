# R15 probe-screened artifact-zoo composition
- REFUTED as a search method: 0 accepted improvements over v11exp. Probe-top-5 == random-5 on 6 cells x 8 fresh seeds (+0.141 vs +0.145 relΔ, p=0.44). Winner's-curse re-test on disjoint seeds: none beats v11exp; 3/5 regress a cell at |t|>3.
- 10-step fidelity probe: rho ~0.75 on std stoch/noisy across distinct artifacts, falls to ~0.2 within a composition neighbourhood; blind to hidim/noisy regressions. Overnight-heavy mixes trade std-stoch (-6%) for hidim (+0.3..0.8).
- FINDING: checkpoints/T5_composed.pkl is bit-identical to artifacts/nanodisco_rule_v10.pkl (T5 == v10).
- v8r ties v11exp on aggregate (-0.023±0.031) but regresses det.
- v11exp MemoryChain converged 1/4 here (reported 2/4) -> seed luck (R19).
