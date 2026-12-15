# P4: single shared read (ND_SINGLE_READ) + glue block (ND_GLUE_BLOCK), both default off
- Patch: arch/patches/P4/patch.diff (rule_episodic.py only); git apply --check OK on HEAD.
- **SR1 (constant-shift lazy decay):** within the float32 noise floor on v11exp M1024 over 150 inner steps; identical sampled actions; grads match to rounding.
  - Error bound diag: sr_rel_err_bound ~1.4e-6. It breaks if decay << 0.9 or live mass approaches 1e-6.
- **Discovery-shape HLO:** -16.2% FLOPs, -8.5% bytes, +1.3% kernels (SR1+GLUE).
- **CPU:** SR1 1.05-1.15x. GLUE is exact but CPU-neutral (-3.8% bytes).
- **SR2** (exact ratio) gives more bytes: not recommended.
- perf_gate with both flags on: PASS, quality ok.
- **Fixed bug** in the prototype: conf_new after decay.
- **T4 plan:** counts plus perf_ab --platform cuda. Flip SR1 on if >=1.1x at B>=512 and the curves stay within the GPU floor.
