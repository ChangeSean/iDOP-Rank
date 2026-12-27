"""Single-edge retention bounds from the original equilibrium of a unit-arrow graph."""
import numpy as np


def local_bounds(p, r, source, target, margins, strength=0.1):
    """Return certificates for the recipient of each edge, in input edge order.

    p and r are the original inputs and equilibrium. Each selected recipient's
    margin is r[i] minus the score at rank k+1 in the original fixed pool.
    Use NaN elsewhere, including when k fills the entire pool. source and target
    are zero-based integer arrays. Opposite arrows are allowed. Self-loops and
    repeated directed edges are not. A false flag calls for a refit.

    drop_bound limits the loss of the recipient's score. local_limit also
    accounts for an originally excluded competitor's potential gain. The
    certificates concern the recipient only, with the pool and quota fixed.
    """
    p, r, margins = (np.asarray(a, dtype=float) for a in (p, r, margins))
    s, t = np.asarray(source), np.asarray(target)
    if p.ndim != 1 or not p.size or r.shape != p.shape or margins.shape != p.shape:
        raise ValueError("Provide matching node vectors.")
    if not (np.isfinite(p).all() and np.isfinite(r).all()) or (p < 0).any():
        raise ValueError("Inputs must be finite and nonnegative and scores finite.")
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("The common edge strength must be finite and positive.")
    if s.ndim != 1 or t.shape != s.shape or (s.size and
            (s.dtype.kind not in "iu" or t.dtype.kind not in "iu")):
        raise ValueError("Provide matching integer edge endpoints.")
    s, t = s.astype(np.intp, copy=False), t.astype(np.intp, copy=False)
    n = len(p)
    if (np.any(s < 0) or np.any(t < 0) or np.any(s >= n) or np.any(t >= n)
            or np.any(s == t) or len(np.unique(s * n + t)) != len(s)):
        raise ValueError("Invalid, repeated or self-directed edge.")

    q = float(strength)
    nu = q / (1 + q)
    flow = q * np.maximum(0., r[s] - r[t])
    residual = r - p + np.bincount(s, flow, n) - np.bincount(t, flow, n)
    eps = float(np.max(np.abs(residual))) + 1e-12
    tol = 1e-8 * max(1., float(p.max()))
    if not np.isfinite(eps) or eps >= 1e-9 * max(1., float(p.max())):
        raise ValueError("Check the original graph, scores and common penalty.")
    lower = np.maximum(0., flow - 2*q*eps)
    upper = flow + 2*q*eps
    positive = lower > 0
    n_in = np.bincount(t[positive], minlength=n)
    n_out = np.bincount(s[positive], minlength=n)
    a = 1 + (n_in[t] - 1)*nu
    b = 1 + (n_out[s] - 1)*nu
    test = positive & np.isfinite(margins[t])
    drop = np.full(len(s), np.nan)
    # Using lower limits for positive counts and outgoing flows is conservative.
    # Group by recipient so its outgoing list is gathered only once.
    for i in np.unique(t[test]):
        edges = np.flatnonzero(test & (t == i))
        g = lower[(s == i) & positive]
        for e in edges:
            drop[e] = upper[e] / (a[e] + np.minimum(a[e]*g/upper[e], nu).sum())
    limit = drop + nu*upper/b
    gap = margins[t] - 2*eps
    return dict(original=test & (margins[t] > 2*flow + tol),
                count_only=test & (gap > upper/a + nu*upper + tol),
                local=test & (gap > limit + tol), drop_bound=drop, local_limit=limit,
                eps=eps, tolerance=tol)
