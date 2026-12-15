# R2 branch-and-tail (BAT): REFUTED
- Memory reset: Spearman with from-scratch fitness is -0.47 to -0.69 at K0=50/100. It selects worse than random (gain -0.6 to -1.0x of full), with CIs excluding 0.
- Memory inherit: K0=50 gives rho 0.31-0.40 (gain 0.38-0.62x). K0=100 gives about 0. K0=250 vs K300 gives about 0. The sign is unstable, so BAT is not usable at any speedup.
- BAT is test-retest reliable (0.73-0.79) yet biased: it measures a different property. lr_scale dominates the local signal, and reset flips its sign.
- The late-window rank information lives in the candidate's OWN trajectory history.
- SIDE WIN: from-scratch truncated at K=50 (production formula) gives rho 0.65 [0.35, 0.80] vs the ceiling 0.59; top-6 gain is 1.08x of full at 1/3 cost, i.e. ~3x cheaper fitness (CI ~1.5-4.5x).
  - Caveat: this works because lr_scale dominates now. Use K=50 as a rotating early filter (K50 for all members, K150 for the top-k), not as the objective.
  - vs K300 target (2 groups): K50 0.38 vs ceiling 0.25.
- Baselines at matched cost: K150 on 1/6 scen gives 0.59x gain at cost 0.167; 2/6 gives 0.71 at 0.333; 3/6 gives 0.90 at 0.5.
- T4 confirm: 4 reps K150 vs K50 at 2 centers (~30 min/center), then an A/B wave of 15 gen K150 vs 45 gen K50, held-out scored.
