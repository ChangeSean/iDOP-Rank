"""iDOP-Rank and comparison methods from a saved graph and a nonnegative abundance contrast.

Matrix rows are targets and columns are sources. No phenotype annotations
are arguments to these functions.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.stats import rankdata

def graph(genes, edges):
    genes = pd.Index(genes)
    t = genes.get_indexer(edges.target)
    s = genes.get_indexer(edges.source)
    if min(t.min(), s.min()) < 0 or np.any(s == t):
        raise ValueError("Invalid endpoint or self-loop")
    g = sparse.csr_matrix((np.ones(len(t)), (t, s)), shape=(len(genes),)*2)
    if g.nnz != len(t):
        raise ValueError("Duplicate directed edge")
    return g

def idop_rank(g, p, strength=0.1):
    """iDOP-Rank scores and transfers by accelerated gradient for the anchored one-sided quadratic objective."""
    t, s = g.nonzero()
    w = strength*g.data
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

# Preserve the existing Python entry point for scripts that call the solver directly.
one_sided = idop_rank

def walks(g, p):
    outdeg = g.getnnz(axis=0)
    kernel = g @ sparse.diags(1./np.maximum(1,outdeg))
    restart = np.column_stack([np.full(len(p), 1./len(p)), p/p.sum()])
    x = restart.copy()
    for _ in range(1000):
        y = .85*(kernel@x) + restart*(.15+.85*x[outdeg==0].sum(axis=0))
        if np.abs(x-y).sum() < 1e-14:
            return y[:,0], y[:,1]
        x = y
    raise ArithmeticError("PageRank did not converge")

def scores(g, p, edges=None):
    if p.min() < 0 or not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError("Invalid prior")
    q = g.maximum(g.T)
    degree = np.asarray(q.sum(axis=0)).ravel()
    lap = sparse.diags(degree)-q
    def symmetric(lam):
        return spsolve((sparse.eye(len(p))+lam*lap).tocsc(), p)
    f, inc, sent = idop_rank(g, p)
    pr, ppr = walks(g,p)
    values = dict(degree=g.getnnz(axis=0)+g.getnnz(axis=1),
                  idop_rank=f, pagerank=pr, ppr=ppr,
                  symmetric=symmetric(.1))
    if edges is not None and 'weight' in edges:
        # The graph was created from the same endpoints. Use its row order.
        v = edges.weight.abs().to_numpy()
        cap = sparse.csr_matrix((v/v.mean(),(edges.t_idx,edges.s_idx)),shape=g.shape)
        cap.eliminate_zeros()
        # Weighted iDOP-Rank scales each transfer by normalized edge magnitude.
        values['weighted'] = idop_rank(cap,p)[0]
        values['ge_fixed'] = values['symmetric']
        grid = [(1./a-1)/np.median(degree) for a in (.90,.75,.50,.25,.10)]
        avg = np.mean([rankdata(-symmetric(lam),method='average') for lam in grid],axis=0)
        values['ge_average'] = len(p)+1.-avg
    return values, inc, sent
