# P5 Brax candidate-parallel line search + wide physics + compile-once (continuous)
- Root cause: brax generalized constraint.force uses jaxopt ProjectedGradient with scan-over-cond line search (maxls 50 halfcheetah / 15 hopper); under vmap every env pays ALL 4x50 LS steps. Solver = ~75% of halfcheetah physics, 46% hopper.
- nanodisco/brax_fast.py: re-implementation installed by monkeypatching brax.generalized.constraint.force at trace time (flag/env NANODISCO_BRAX_LS; default off = never imported).
  * ref / while (CB2) / parallel_exact: BITWISE identical to original (while: hopper+halfcheetah multiple B; parallel_exact halfcheetah B256 T1000).
  * chunked:C (recommended) / parallel: rounding-class (matmul vs matvec order) -> chaos-level divergence on halfcheetah, BELOW a 1-ulp initial-state perturbation; return stats identical (delta 0.12 SE); hopper return identical to 6e-5.
- CPU speedups: physics halfcheetah B512 chunked:16 3.71x (B128 1.84x); while exact 1.29x (B128). hopper ~1.10-1.13x.
  E2E cont learner (cont_evaluate): halfcheetah B512 3.20x (+compile_once 3.45x), B128 1.58x; hopper B512 1.26x, B128 1.0x. Compile 91.9s->38.7s.
- CB5 compile-once (cont_evaluate): 5x per-call for 2nd+ rules (compile reuse), no steady-state gain.
- CB3 wide physics (cont_discovery): no CPU gain (saturated); T4-only.
- Risks: while-loop variants not reverse-differentiable (no current driver needs it); global monkeypatch; depends on brax 0.14.x internals; mujoco==3.3.7 pin needed (mujoco 4.1 breaks brax 0.14.2).
- Class: 'while' exact (safe default candidate); chunked = rounding (training stochastic anyway -> allowed per rules if curves don't degrade; halfcheetah learner curves match within chaos wobble).
- T4 plan: cont_physics_ab across envs at B512-8192; parallel_exact may become fast on GPU (exact fast path).
- Patch requested verbatim (19.8 KB).

## Patch received 22:10 (2 parts), transcribed patches/P5/patch.diff sha c3406ede..., git apply --check OK on 9d056a9.
Files: nanodisco/brax_fast.py (new; modes original/ref/while/parallel/parallel_while/parallel_exact/chunked[:C]; install() via NANODISCO_BRAX_LS), bench/cont_discovery.py (NANODISCO_WIDE=1 CB3), bench/cont_evaluate.py (NANODISCO_COMPILE_ONCE=1 CB5), nanodisco/contenvs.py (backend=, linesearch=), bench/cont_physics_ab.py (new A/B harness).
PINS: jax==0.12.1 jaxlib==0.12.1 brax==0.14.2 jaxopt==0.8.5 mujoco==3.3.7 mujoco-mjx==3.3.7 (mujoco 4.1 breaks brax 0.14.2).
