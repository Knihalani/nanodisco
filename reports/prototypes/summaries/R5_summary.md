# R5 Brax backend quality
- All cont envs (incl Backflip via Humanoid inheritance) run on GENERALIZED (no backend= passed). mujoco must be pinned <4 (3.3.7) for spring/positional to init with brax 0.14.2.
- Physics tps spring/gen CPU: halfcheetah 3.2-4.4x, humanoid 3.4-4.2x, hopper 9-11.5x, ant 1.65-2.1x. Positional unreliable (ant 0.65x, halfcheetah 1.1-1.5x).
- End-to-end rule inner loop CPU B128: spring x3.1 (hopper) to x3.2 (halfcheetah); Amdahl decomposition verified (pred 3.2 vs 3.1).
- Fidelity: dims identical, but dynamics differ materially (decorrelate within 10 steps, 100-400x chaos control); termination timing ~2x later; ant rarely terminates.
- Ranking transfer INCONCLUSIVE at CPU budgets (nothing separates from init). WARNING: sim-to-sim gap is method-dependent (PPO +0.94, contsup +0.72, wave2 +0.08 on spring) -> margins would be biased.
- Verdict: spring OK only for screening with all claims re-measured on generalized; needs T4 discovery A/B (Spearman of fitness across >=20 candidates). Semantic change; NOT an exact throughput win. Backflip/ppo_clean owned by another agent -> don't touch.
