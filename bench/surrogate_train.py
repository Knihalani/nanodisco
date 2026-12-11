"""Train and validate fitness surrogates on collected (headv, curve) data.

Tests the key question: how much of a learning curve must we observe before
final quality is predictable?  Compares ridge and MLP models at increasing
early-fractions, measured by Spearman rank correlation (what CMA selection
needs) on a held-out split.
"""
import numpy as np
import sys
np.set_printoptions(suppress=True)

d = np.load("bench/surrogate_data.npz")
headvs, curves = d["headvs"], d["curves"]  # (N, ncells, K) with NaN at non-validated steps
idx = sorted(set(list(range(0, curves.shape[-1], 5)) + [curves.shape[-1] - 1]))
curves = curves[:, :, idx]
N, NC, NP = curves.shape
print(f"N={N} cells={NC} pts={NP} nanfrac={np.isnan(curves).mean():.3f}")

def strict_agg(vals):
    vals = np.asarray(vals)
    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        return -10.0
    late = vals[-8:]
    lmin = np.min(late[np.isfinite(late)]) if np.any(np.isfinite(late)) else -10
    return 0.25 * np.nanmean(vals) + 0.35 * np.nanmean(vals[-5:]) + 0.40 * lmin

# target: mean strict agg across cells
y = np.array([np.mean([strict_agg(curves[i, c]) for c in range(NC)]) for i in range(N)])
print("target stats: mean %.3f std %.3f min %.3f max %.3f" % (y.mean(), y.std(), y.min(), y.max()))

rng = np.random.default_rng(0)
perm = rng.permutation(N)
nval = N // 4
ival, itr = perm[:nval], perm[nval:]

def spearman(a, b):
    from scipy.stats import spearmanr
    return spearmanr(a, b).statistic

def rankdata_np(a):
    order = np.argsort(a)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(a))
    return ranks

def spearman_np(a, b):
    ra, rb = rankdata_np(a), rankdata_np(b)
    ra = (ra - ra.mean()) / (ra.std() + 1e-9)
    rb = (rb - rb.mean()) / (rb.std() + 1e-9)
    return float((ra * rb).mean())

def featurize(frac_pts):
    # headv + first frac_pts curve points from each cell (normalized)
    X = [headvs]
    for c in range(NC):
        X.append(curves[:, c, :frac_pts])
    return np.concatenate(X, axis=1)

import jax, jax.numpy as jnp

results = {}
for frac in [0, 6, 10, 15, 30]:
    X = featurize(frac) if frac > 0 else headvs
    Xtr, Xv, ytr, yv = X[itr], X[ival], y[itr], y[ival]
    # standardize
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    ymu, ysd = ytr.mean(), ytr.std() + 1e-6
    Xtrn, Xvn = (Xtr - mu) / sd, (Xv - mu) / sd
    # ridge baseline
    lam = 1.0
    W = np.linalg.solve(Xtrn.T @ Xtrn + lam * np.eye(Xtrn.shape[1]), Xtrn.T @ ((ytr - ymu) / ysd))
    pr = Xvn @ W
    rho_ridge = spearman_np(pr, yv)
    # MLP
    key = jax.random.PRNGKey(0)
    d_in = Xtrn.shape[1]
    h = 128
    k1, k2 = jax.random.split(key)
    W1 = jax.random.normal(k1, (d_in, h)) * (2.0 / d_in) ** 0.5
    b1 = jnp.zeros(h)
    W2 = jax.random.normal(k2, (h, 1)) * (2.0 / h) ** 0.5
    b2 = jnp.zeros(1)
    params = [W1, b1, W2, b2]
    Xt, yt = jnp.array(Xtrn), jnp.array((ytr - ymu) / ysd)
    Xvj = jnp.array(Xvn)
    def loss(p):
        h1 = jnp.tanh(Xt @ p[0] + p[1])
        out = (h1 @ p[2] + p[3]).squeeze(-1)
        return jnp.mean((out - yt) ** 2)
    gl = jax.jit(jax.value_and_grad(loss))
    step = jax.jit(lambda p, g, lr=3e-3: [pi - lr * gi for pi, gi in zip(p, g)])
    for it in range(4000):
        l, g = gl(params)
        params = step(params, g)
    h1 = jnp.tanh(Xvj @ params[0] + params[1])
    pv = np.array((h1 @ params[2] + params[3]).squeeze(-1))
    rho_mlp = spearman_np(pv, yv)
    mse = float(np.mean((pv - (yv - ymu) / ysd) ** 2))
    results[frac] = (rho_ridge, rho_mlp, mse)
    print(f"frac={frac:3d} ({100*frac//NP if NP else 0:3d}% of curve): ridge rho={rho_ridge:.3f}  mlp rho={rho_mlp:.3f}  val_mse={mse:.3f}", flush=True)

np.savez("bench/surrogate_model.npz", results=np.array([(f,)+v for f, v in results.items()]))
