"""Fitness-objective helpers for blackbox discovery (flag-gated alternatives).

The legacy strict objective is

    0.25 * nanmean(vals) + 0.35 * nanmean(vals[-25:]) + 0.40 * latemin

where `vals` is the per-inner-step validation curve with NaN at non-validated
steps.  With validation_stride > 1 the last 8 entries are mostly NaN, and the
NaN fill (-1 for regret/catch, 0 for pixel rates) is below/at every finite
value, so `latemin` is the fill constant: 40% of the weight carries no signal.
`curve_fitness` keeps the legacy formula bit-for-bit under late_mode="legacy"
and offers working late-window anti-collapse statistics over the validated
points only.

Term-level helpers (`standardize_terms`, `term_reliability`,
`progress_weights`) are host-side numpy and only used when their flags are on.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

LATE_MODES = ("legacy", "min", "softmin", "drawdown")


def validated_index(K, stride):
  """Static indices at which scan_online_inner_updates_adam_curve validates."""
  return np.array([i for i in range(K) if (i % stride) == 0 or i == K - 1], dtype=np.int32)


def curve_fitness(vals, late_mode="legacy", stride=5, late_points=6, fill=-1.0,
                  legacy_late=8, tail=25, temp=0.25):
  """Scalar fitness of a validation curve (NaN at non-validated steps).

  late_mode:
    legacy   -- original strict formula (late-min over last `legacy_late` raw
                entries with NaN->`fill`); bitwise identical to the old code.
    min      -- hard min over the last `late_points` *validated* points.
    softmin  -- mean - temp-scaled soft deficit: -t*log(mean(exp(-(x-mean)/t)))+mean
                with t = temp * (window std + 1e-3 * |window mean| + 1e-6); scale-free,
                between min (t->0) and mean (t->inf).
    drawdown -- mean of the last `late_points` validated points minus the max
                drawdown (peak-to-trough below the running peak) within them.
  """
  if late_mode == "legacy":
    late = vals[-legacy_late:]
    finite = jnp.isfinite(late)
    latemin = jnp.min(jnp.where(finite, late, fill))
    return 0.25 * jnp.nanmean(vals) + 0.35 * jnp.nanmean(vals[-tail:]) + 0.40 * latemin
  idx = validated_index(int(vals.shape[0]), int(stride))
  pts = vals[idx]
  # A diverged inner run yields non-finite validations: treat as the fill value
  # (the legacy "collapse" penalty), which now only fires when it should.
  pts = jnp.where(jnp.isfinite(pts), pts, fill)
  win = pts[-late_points:]
  if late_mode == "min":
    late = jnp.min(win)
  elif late_mode == "softmin":
    m = jnp.mean(win)
    t = temp * (jnp.std(win) + 1e-3 * jnp.abs(m) + 1e-6)
    t = jax.lax.stop_gradient(t)
    late = m - t * jnp.log(jnp.mean(jnp.exp(-(win - m) / t)))
  elif late_mode == "drawdown":
    peak = jax.lax.cummax(win, axis=0)
    late = jnp.mean(win) - jnp.max(peak - win)
  else:
    raise ValueError(late_mode)
  ntail = max(1, int(np.sum(idx >= int(vals.shape[0]) - tail)))
  return 0.25 * jnp.mean(pts) + 0.35 * jnp.mean(pts[-ntail:]) + 0.40 * late


def standardize_terms(per_term, mode):
  """Within-population per-term standardization of an (nterms, pop) array."""
  x = np.asarray(per_term, dtype=np.float64)
  if mode in (None, "none"):
    return x
  if mode == "rank":
    # centered ranks in [-0.5, 0.5]; ties share their average rank
    from scipy.stats import rankdata
    r = np.stack([rankdata(row) for row in x])
    return (r - 1.0) / max(x.shape[1] - 1, 1) - 0.5
  if mode == "z":
    mu = np.mean(x, axis=1, keepdims=True)
    sd = np.std(x, axis=1, keepdims=True)
    return (x - mu) / (sd + 1e-12)
  raise ValueError(mode)


GROUP_AGGS = (None, "softmin", "min")


def aggregate_terms(z, w, mode, temp=1.0):
  """Non-compensatory per-candidate aggregation of standardized terms z (nterms, pop)
  with weights w (nterms,): "softmin" = -T*log(sum_g w_g exp(-z_g/T)) (w normalized;
  T->inf gives the weighted mean, T->0 the min over w_g > 0); "min" = min over w_g > 0."""
  z = np.asarray(z, dtype=np.float64)
  w = np.asarray(w, dtype=np.float64).reshape((-1,) + (1,) * (z.ndim - 1))
  w = w / np.sum(w)
  if mode == "min":
    return np.min(np.where(w > 0, z, np.inf), axis=0)
  if mode == "softmin":
    t = float(temp)
    a = -z / t
    m = np.max(np.where(w > 0, a, -np.inf), axis=0)
    e = np.exp(np.where(w > 0, a - m, -np.inf))  # zero-weight terms contribute exactly 0
    return -t * (m + np.log(np.sum(w * e, axis=0)))
  raise ValueError(mode)


def term_reliability(per_scen):
  """Reliability of the member ranking from a (pop, scen) replicate matrix.

  Two-way (member x scenario) decomposition: scenario main effects are shared
  by all members (common random numbers) and do not affect ranking, so the
  noise is the member x scenario interaction.  Returns
  signal / (signal + noise) of the scenario-mean, in [0, 1].
  """
  f = np.asarray(per_scen, dtype=np.float64)
  P, S = f.shape
  if S < 2 or P < 3:
    return np.nan
  rm = f.mean(axis=1, keepdims=True); cm = f.mean(axis=0, keepdims=True)
  resid = f - rm - cm + f.mean()
  noise = np.sum(resid ** 2) / ((P - 1) * (S - 1)) / S
  total = np.var(rm[:, 0], ddof=1)
  signal = max(total - noise, 0.0)
  return float(signal / (signal + noise + 1e-30))


def reliability_weights(w, rel, default=0.5, floor=0.05):
  """Scale term weights by estimated reliability; NaN reliability -> default."""
  rel = np.where(np.isfinite(rel), rel, default)
  w2 = np.asarray(w) * np.maximum(rel, floor)
  return w2 / np.sum(w2)


def progress_weights(ema, ref, spread, eta=1.0):
  """Scale-invariant adversarial weights: each term's EMA level is measured as
  progress from its own reference in units of its own population spread, so
  terms with large raw offsets (catch ~-1 vs regret ~-0.05) no longer pin
  the cap.  Least-improved terms get the most weight."""
  z = (np.asarray(ema) - np.asarray(ref)) / (np.asarray(spread) + 1e-12)
  z = z - np.mean(z)
  return np.exp(-eta * z / (np.std(z) + 1.0))
