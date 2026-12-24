"""iDOP-Rank and comparison methods from a saved graph and a nonnegative initial score vector.

Matrix rows are targets and columns are sources. No phenotype annotations
are arguments to these functions.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

def idop_rank(g, p, strength=0.1):
    """iDOP-Rank scores and transfers by accelerated gradient for the anchored one-sided quadratic objective."""
    t, s = g.nonzero()
    w = np.full(len(t), strength)
    n = len(p)
    d = np.bincount(t, w, n) + np.bincount(s, w, n)
    L = 1.0 + 2.0*d.max()
    momentum = (np.sqrt(L)-1)/(np.sqrt(L)+1)
    x = y = p.copy()
    for _ in range(30000):
        transfer = w*np.maximum(y[s]-y[t], 0)
        incoming = np.bincount(t, transfer, n)
        outgoing = np.bincount(s, transfer, n)
        gradient = (y-p) + outgoing-incoming
        if np.abs(gradient).max() < 1e-11 * max(1.,p.max()):
            np.testing.assert_allclose(y.sum(), p.sum(), atol=1e-9, rtol=1e-10)
            np.testing.assert_allclose(y, p+incoming-outgoing, atol=1e-9)
            return y, incoming, outgoing
        new = y-gradient/L
        y = new + momentum*(new-x)
        x = new
    raise ArithmeticError("Ranking did not converge")


def personalized_pagerank(g, p):
    """Use p for restart and redistribute mass at sinks to that distribution."""
    outdeg = g.getnnz(axis=0)
    kernel = g @ sparse.diags(1. / np.maximum(1, outdeg))
    restart = p / p.sum()
    x = restart.copy()
    for _ in range(1000):
        y = .85 * (kernel @ x) + restart * (.15 + .85 * x[outdeg == 0].sum())
        if np.abs(x - y).sum() < 1e-14:
            return y
        x = y
    raise ArithmeticError("Personalized PageRank did not converge")


def scores(g, p):
    """Rank the same inputs by iDOP-Rank, PPR and regularized Laplacian (RL)."""
    if p.min() < 0 or not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError("Invalid prior")
    q = g.maximum(g.T)
    lap = sparse.diags(np.asarray(q.sum(axis=0)).ravel()) - q
    rl = spsolve((sparse.eye(len(p)) + .1 * lap).tocsc(), p)
    f, inc, sent = idop_rank(g, p)
    return dict(idop_rank=f, ppr=personalized_pagerank(g, p), symmetric=rl), inc, sent
