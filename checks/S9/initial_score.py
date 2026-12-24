"""Working initialization for iDOP-Rank. Rows are specimens, columns are nodes.
Pass positive measurements in their original (non-logarithmic) units and an
explicit treatment indicator. Missing observations are omitted node by node.
"""
import numpy as np


def initial_score(abundance, treated):
    x = np.asarray(abundance, dtype=float)
    flag = np.asarray(treated)
    if x.ndim != 2 or flag.shape != (len(x),) or flag.dtype.kind not in "biu" or not np.isin(flag,[0,1]).all():
        raise ValueError("Use a specimen-by-node matrix and a 0/1 or Boolean treatment vector.")
    flag = flag.astype(bool)
    if not flag.any() or flag.all():
        raise ValueError("Include both treatment (1) and control (0) samples.")
    if np.any(np.isinf(x)) or np.any(x<0):
        raise ValueError("Expected nonnegative raw abundance. Convert log data back before computing arithmetic means.")
    a,b = x[flag],x[~flag]
    na,nb = np.isfinite(a).sum(0),np.isfinite(b).sum(0)
    if np.any((na==0)|(nb==0)):
        raise ValueError("At least one node lacks data in one group. Resolve eligibility before ranking.")
    ma, mb = np.nanmean(a, axis=0), np.nanmean(b, axis=0)
    if np.any(mb <= 0):
        raise ValueError("Control means must be positive.")
    out = np.abs(ma - mb) / mb
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite initial scores.")
    return out
