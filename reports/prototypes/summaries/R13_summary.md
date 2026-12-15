# R13 oracle-ceiling decomposition
- Frontier is TARGET-side. Unchanged learner with oracle targets: MemoryChain 8/8 (pooled 24/24) converge, 0 inversions over 256k; v11exp 3/8 (Fisher p=0.026 / 3e-4).
- Finite MDPs: oracle beta=3 modal regret 2.7-8.2x lower than v11exp, non-overlapping per seed; 66-88% of rule regret removable by perfect targets.
- Mechanism: failing rule targets ECHO the agent's own argmax (agreement 0.99-1.0, correctness 0.5). iid-noised 60%-correct oracle still 8/8; 70% self-echo reproduces failure 0/8. dir_cos is a poor fidelity metric; matched-cosine iid noise is worse than rule.
- MPO with exact Q^pi (realizable) is 3-5x better than v11exp on stoch/noisy/hidim.
- Std cells show no inversion up to K600.
- Recommend: objective term penalizing self-echo (agreement minus correctness at decision steps); use exact-Q^pi MPO as reference/teacher. Agent-side floor ~12-30% of rule regret.
