# R12 axis-conflict geometry in head space (constrained_final, 160 antithetic pairs x 4 CRN instance sets)
- Instance-general gradient reliability: base16 MDP 0.53; MemoryChain 0.18; hidim_stoch 0.02, catch -0.01, Breakout 0.02 (unmeasurable at reduced scale).
- cos(base16, MC) = -0.17 [-0.41, +0.08], so the decision rule is NOT triggered; the 2-set -0.24 did not replicate across set-pairs (-0.24..+0.04). A common ascent direction exists (MGDA).
- BINDING ISSUE = SCALE/NOISE: summed fitness variance is ~0% MDP, 33-49% catch (almost pure instance noise), 42-63% MC (threshold jumps). The equal-weight summed direction gives base16 -0.07 [-0.31, +0.19] of its max rate, i.e. ES makes ~0 MDP progress -> random-walk MDP drift (consistent with R3: 4/6 waves not real).
- Not a tight Pareto front at sigma scale: MDP flat near a local max; MC gains are mostly MDP-neutral.
- Implication: per-term normalization / reliability weighting (S2-B/S3-7) + more catch/pixel instances (S2-C/S2-G) matter far more than conflict-resolution machinery. Corroborates R1, R10.
