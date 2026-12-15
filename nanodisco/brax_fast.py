"""Faster drop-in constraint solver for Brax's 'generalized' backend (opt-in).

Brax's generalized pipeline solves the contact/limit LCP with
``jaxopt.ProjectedGradient`` (FISTA + backtracking line search,
``maxiter=sys.solver_iterations``, ``maxls=sys.solver_maxls``,
``implicit_diff=False``).  With ``implicit_diff=False`` jaxopt unrolls both
loops as ``lax.scan`` over ``lax.cond``; under ``vmap`` (every batched env) the
cond becomes a select, so every env pays the full ``maxls`` sequential
line-search steps (50 for halfcheetah, 15 for hopper/walker/ant) inside every
outer iteration of every physics substep.

This module re-implements exactly the same algorithm (same objective, same
gradient, same step-size schedule, same acceptance test, same restart rule)
and offers different loop strategies.  ``install(mode)`` replaces
``brax.generalized.constraint.force`` (a module attribute looked up at trace
time by ``brax.generalized.pipeline``); nothing in site-packages is edited.

Modes
  'original' : jaxopt itself (no patch; default everywhere).
  'ref'      : this re-implementation with jaxopt's scan/cond loops
               (sanity check: should be bitwise identical to 'original').
  'while'    : CB2, early exit.  Line search and outer loop are
               ``lax.while_loop``s; same accepted step, stops as soon as every
               lane in the batch has accepted.  Exact (same ops, same order).
               Not reverse-mode differentiable (BPTT through physics).
  'parallel' : CB1.  All ``maxls`` candidate step sizes are proposed at once
               (vmapped over candidates, so the objective becomes one batched
               mat-mat product), the first acceptable one is selected:
               same accepted step without the sequential scan.  Equal up to
               floating-point rounding of the batched objective; outer loop
               stays a scan (reverse-mode differentiable).
  'parallel_while' : CB1 line search + while outer loop.
  'chunked[:C]' : CB1+CB2 (recommended).  Candidates proposed C at a time
               (default 8) inside a while loop that stops at the first chunk
               holding an acceptable step; outer loop is a while loop.  Same
               numerics as 'parallel' (rounding), work ~ max accepted k in the
               batch instead of maxls.  Not reverse-mode differentiable.
  'parallel_exact' : CB1 with per-candidate operands materialised so the
               objective lowers to the original batched mat-vec: bit-identical
               trajectories on CPU, but slower there (K copies of the A matrix).
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp

MODES = ("original", "ref", "while", "parallel", "parallel_while", "parallel_exact", "chunked")
_ORIGINAL_FORCE = None
_ACTIVE = "original"

# jaxopt ProjectedGradient defaults used by brax (not overridden there).
_TOL = 1e-3
_DECREASE = 0.5


def _relu(x):
  return jax.nn.relu(x)  # jaxopt.projection.projection_non_negative


def _vdot(a, b):
  return jnp.vdot(a, b, precision=jax.lax.Precision.HIGHEST)


def _sqnorm(x):
  return jnp.sum(jnp.square(x.real) + jnp.square(x.imag))


def _while(cond_fun, body_fun, init_val, maxiter, use_lax_while):
  """jaxopt.loop.while_loop semantics (unroll=True,jit=True -> scan/cond)."""
  if use_lax_while:
    def c(v):
      it, val = v
      return jnp.logical_and(cond_fun(val), it <= maxiter - 1)

    def b(v):
      it, val = v
      return it + 1, body_fun(val)

    return jax.lax.while_loop(c, b, (0, init_val))[1]

  def _iter(val):
    nv = body_fun(val)
    return nv, cond_fun(nv)

  def _fun(tup, _):
    val, cond = tup
    return jax.lax.cond(cond, _iter, lambda x: (x, False), val), None

  return jax.lax.scan(_fun, (init_val, cond_fun(init_val)), None, length=maxiter)[0][0]


def solve(a, b, maxiter: int, maxls: int, mode: str):
  """argmin_{x>=0} 0.5||a x + b||^2 by jaxopt-identical projected FISTA."""

  def fun(x):
    residual = a @ x + b
    return jnp.sum(0.5 * residual ** 2)

  value_and_grad = jax.value_and_grad(fun)
  eps_like = lambda v: jnp.finfo(v.dtype).eps

  def accept_fails(x, fx, gx, next_x, s, a_=None, b_=None):
    # jaxopt fista_line_search cond_fun: True == keep backtracking
    diff_x = next_x - x
    sqdist = _sqnorm(diff_x)
    f_next = fun(next_x) if a_ is None else jnp.sum(0.5 * (a_ @ next_x + b_) ** 2)
    fun_decrease = s * (f_next - fx)
    condition = s * _vdot(diff_x, gx) + 0.5 * sqdist
    return fun_decrease > condition + eps_like(fx)

  def prox_grad(x, g, s):
    return _relu(x + (-s) * g)

  def line_search_seq(x, fx, gx, s, use_lax_while):
    def cond_fun(pair):
      return accept_fails(x, fx, gx, pair[0], pair[1])

    def body_fun(pair):
      ns = pair[1] * _DECREASE
      return prox_grad(x, gx, ns), ns

    return _while(cond_fun, body_fun, (prox_grad(x, gx, s), s), maxls, use_lax_while)

  def line_search_parallel(x, fx, gx, s, exact):
    # candidate k = s * d^k (sequential products: identical bits to the scan)
    steps = [s]
    for _ in range(maxls):
      steps.append(steps[-1] * _DECREASE)
    steps = jnp.stack(steps)                                     # (maxls+1,)
    cands = jax.vmap(lambda sk: prox_grad(x, gx, sk))(steps)     # (maxls+1, n)
    # the scan checks candidates 0..maxls-1; candidate maxls is taken unchecked
    # exact=False: the K objective evaluations become one mat-mat product
    # (fast; accumulation order can differ from the mat-vec -> rounding-level
    # differences that can flip a borderline acceptance).  exact=True: every
    # operand is materialised per candidate so the objective lowers to the same
    # batched mat-vec as the sequential search (bit-identical on CPU, but
    # K x the memory traffic for `a`: slower on CPU).
    k = maxls
    if exact:
      bc = lambda v: jnp.broadcast_to(v, (k,) + v.shape)
      fails = jax.vmap(accept_fails)(bc(x), bc(fx), bc(gx), cands[:k], steps[:k], bc(a), bc(b))
    else:
      fails = jax.vmap(lambda xk, sk: accept_fails(x, fx, gx, xk, sk))(cands[:k], steps[:k])
    fails = jnp.concatenate([fails, jnp.zeros((1,), dtype=bool)])
    idx = jnp.argmin(fails)                                      # first False
    return cands[idx], steps[idx]

  def line_search_chunked(x, fx, gx, s, chunk):
    # Same selection as line_search_parallel, but candidates are proposed
    # `chunk` at a time inside a lax.while_loop that stops at the first chunk
    # containing an acceptable step (accepted k is almost always <= 3).
    steps = [s]
    for _ in range(maxls):
      steps.append(steps[-1] * _DECREASE)
    steps = jnp.stack(steps)                                     # (maxls+1,)
    nchunks = -(-maxls // chunk)
    lane = jnp.arange(chunk)

    def cond(c):
      j, found = c
      return (found < 0) & (j < nchunks)

    def body(c):
      j, found = c
      ks = j * chunk + lane
      sk = steps[jnp.minimum(ks, maxls - 1)]
      xk = jax.vmap(lambda v: prox_grad(x, gx, v))(sk)
      fails = jax.vmap(lambda a_, b_: accept_fails(x, fx, gx, a_, b_))(xk, sk) | (ks >= maxls)
      pos = jnp.argmin(fails)
      found = jnp.where(fails[pos], -1, ks[pos])
      return j + 1, found

    _, found = jax.lax.while_loop(cond, body, (jnp.asarray(0), jnp.asarray(-1)))
    idx = jnp.where(found < 0, maxls, found)
    sk = steps[idx]
    return prox_grad(x, gx, sk), sk

  chunked = mode.startswith("chunked")
  chunk = int(mode.split(":")[1]) if ":" in mode else 8
  parallel = mode.startswith("parallel")
  exact = mode == "parallel_exact"
  ls_while = mode == "while"
  outer_while = mode in ("while", "parallel_while") or chunked

  def update(state):
    x, y, t, s, _err = state
    fy, gy = value_and_grad(y)
    if chunked:
      next_x, ns = line_search_chunked(y, fy, gy, s, chunk)
    elif parallel:
      next_x, ns = line_search_parallel(y, fy, gy, s, exact)
    else:
      next_x, ns = line_search_seq(y, fy, gy, s, ls_while)
    ns = jnp.where(ns <= 1e-6, 1.0, ns / _DECREASE)
    next_t = 0.5 * (1 + jnp.sqrt(1 + 4 * t ** 2))
    diff_x = next_x - x
    next_y = next_x + ((t - 1) / next_t) * diff_x
    err = jnp.sqrt(_sqnorm(diff_x)) / ns
    dt = x.dtype
    return (next_x, next_y, next_t, jnp.asarray(ns, dt), jnp.asarray(err, dt))

  x0 = jnp.zeros_like(b)
  dt = x0.dtype
  init = (x0, x0, jnp.asarray(1.0), jnp.asarray(1.0, dt), jnp.asarray(jnp.inf, dt))
  first = update(init)
  final = _while(lambda st: st[4] > _TOL, update, first, maxiter - 1, outer_while)
  return final[0]


def _make_force(mode):
  def force(sys, state):
    if state.con_jac.shape[0] == 0:
      return jnp.zeros(sys.qd_size())
    a = state.con_jac @ state.mass_mx_inv @ state.con_jac.T
    a = a + jnp.diag(state.con_diag)
    b = state.con_jac @ state.mass_mx_inv @ state.qf_smooth - state.con_aref
    x = solve(a, b, sys.solver_iterations, sys.solver_maxls, mode)
    return state.con_jac.T @ x
  force.nanodisco_mode = mode
  return force


def install(mode: str | None = None) -> str:
  """Select the generalized-backend constraint solver (global, trace-time).

  mode=None reads NANODISCO_BRAX_LS (default 'original').  Functions already
  traced/jitted keep the solver they were traced with.
  """
  global _ORIGINAL_FORCE, _ACTIVE
  if mode is None:
    mode = os.environ.get("NANODISCO_BRAX_LS", "original")
  if mode.split(":")[0] not in MODES:
    raise ValueError(f"unknown brax line-search mode {mode!r}; choose from {MODES}")
  from brax.generalized import constraint
  if _ORIGINAL_FORCE is None:
    _ORIGINAL_FORCE = constraint.force
  constraint.force = _ORIGINAL_FORCE if mode == "original" else _make_force(mode)
  _ACTIVE = mode
  return mode


def active() -> str:
  return _ACTIVE
