"""Reverse-mode-differentiable mujoco solver patch.

mujoco's mjx constraint solver runs its main Newton/CG loop as
jax.lax.while_loop with dynamic start/stop, which reverse-mode autodiff
cannot touch -- making physics-inclusive meta-training impossible on any
mjx env.  mujoco itself ships the fix: `_while_loop_scan`, a scan-based
loop that is mathematically identical (no-op after convergence) but
reverse-mode safe, used for the line search but not the main loop.

This module rewrites the installed solver.py once per environment, and is
imported for side effects by mjxhand.  Idempotent.  Physics numerics are
unchanged (verified bit-identical qpos/reward over 30-step rollouts, and
naconmax reduction to 2048 verified bit-identical as well).
"""
import re


def apply():
  try:
    import mujoco.mjx._src.solver as solver_mod
  except Exception:
    return False
  path = solver_mod.__file__
  src = open(path).read()
  marker = "nanodisco patch: reverse-mode differentiable solver"
  if marker in src:
    return True
  old = "    ctx = jax.lax.while_loop(cond, body, ctx)"
  new = "    ctx = _while_loop_scan(cond, body, ctx, m.opt.iterations)  # " + marker
  if old not in src:
    return False
  open(path, "w").write(src.replace(old, new))
  return True


apply()
