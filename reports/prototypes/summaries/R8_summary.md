# R8: meta-gradient subspace vs black-box signal
Verdict: mostly REFUTES GS-CMA's 3-17x.

## Gradient behaviour
- TB1 K20 gradients agree across cells (cos 0.40 v2, 0.28 v11exp). The shared direction is ~lr_scale (27%) + pi_gain (65%), and it is the same at v2 and v11exp (cos 0.98).
- TB5 gradients explode (norm x250-1e5) and point in random directions.

## v2 (surrogate data, n=256)
- The TB1 subspace holds 15-23% [9-31%] of the linear-gradient power. That is a 15-45x concentration vs a random subspace. A two-coordinate prior (lr_scale, pi_gain.b) alone already holds 12%.
- **The SIGN IS WRONG.** The TB1 ascent is anti-aligned with the long-horizon ridge gradient (cos -0.41 to -0.49). This is short-horizon bias: it always asks for a higher inner LR.
- CMA itself moved lr_scale 1.07 -> 0.29, the opposite way.
- 50-60% of fitness variance is nonlinear/chaotic nugget.

## v11exp direct test (7 seeds, CRN, 399 K150 evals)
- No gradient direction beats random at any step size.
- TB5 and TB1_K100 are significantly WORSE than random.
- TB1 is a sensitivity direction (a cliff on the low-LR side), not an ascent direction.

## Multiplier
- About 1.2-1.3x (Amdahl bound) on v2; ~1x at v11exp.
- Combined with R4 (gsub 3.2x at K50, but it degrades at K150): GS-CMA is horizon-biased. At most, use it as a sign-agnostic subspace with a periodic refresh, and test it at train K = eval K = 150.

## T4 confirm
- A surrogate dataset at v11exp.
- Gradient-subspace CMA vs plain CMA head-to-head, with a sign-flip control.
