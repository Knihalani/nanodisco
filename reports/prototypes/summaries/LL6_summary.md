# LL6 exact-regret AUC fitness implementation + cost
- Vectorized exact softmax-policy regret over ALL (lane,t,s) via backward induction; matches slow float64 reference to 1.5e-6 (4 groups x 8 families). PASS.
- COST: ND_FITNESS=exact_auc is CHEAPER than production: -15.2% CPU per group fitness at K150 (7 groups; drops sequential modal_returns rollout). Validation share 24% -> 10%. Per val point ~3x faster CPU, 0.8x FLOPs, 0.58x launches. exact_auc_mix (+modal) +3.9%.
- => R10's ~17x equivalent-evals signal comes with a ~1.15-1.18x throughput GAIN, not a cost. Top combined lever (semantic-by-design; needs T4 A/B for objective change).
- Pieces: A exact_policy_regret (pure add), B stride diagonal fix (changes prod), C latemin recorded_points fix (changes prod; overlaps P1b -> take one), D ND_FITNESS flag + per-group pop z-score + catch x0.25 (default bit-identical), E bench tools.
- Caveats: normalization choices (per-step H-t scale, z-score, catch 0.25) are LL6's reconstruction of R10 c-z' -> check vs R10. full_fitness scalar path uses raw weighted sum. blackbox_cma/catchfocus/pixel not wired.
- Patch: arriving as LOWLEVEL LL6 PATCH.
- LOCAL VERIFICATION (main session): transcribed A-D apply clean on HEAD; bench/exact_regret_check.py PASS locally with identical worst-case numbers (vpi 1.52e-6, reg 1.24e-6). E files at patches/LL6/E/.
- R10 normalisation NOT confirmed (R10 code unavailable): per-step (H-t) scaling is LL6's choice. R10 summary says "AUC over all 31 validation points, per-group z-score" — consistent; the per-step scale is the only open choice. T4 A/B decides.
- CONFLICT: D_flag + C_latemin edit blackbox_groups.py, which P1a also edits heavily -> rebase onto P1a at implementation.
