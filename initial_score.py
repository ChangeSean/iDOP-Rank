"""Working initialization for iDOP-Rank. Rows are specimens, columns are nodes.
Pass positive measurements in their original (non-logarithmic) units and an
explicit treatment indicator. Missing observations are omitted node by node.
"""
import numpy as np

DEFAULT = "rel_control"
SENSITIVITY = ("delta_log", "cohen_log")

def initial_score(abundance, treated, method=DEFAULT):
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
    if method=="rel_control":
        ma,mb = np.nanmean(a,axis=0),np.nanmean(b,axis=0)
        if np.any(mb<=0):
            raise ValueError("Control mean must be positive at each node. No pseudocount was added.")
        out = np.abs(ma-mb)/mb
    elif method in SENSITIVITY:
        if np.any(x==0):
            raise ValueError("The log2 sensitivity inputs need positive measurements.")
        la,lb = np.log2(a),np.log2(b)
        out = np.abs(np.nanmean(la,0)-np.nanmean(lb,0))
        if method=="cohen_log":
            if np.any((na<2)|(nb<2)):
                raise ValueError("Cohen's d needs at least two observations per arm.")
            pooled = np.sqrt(((na-1)*np.nanvar(la,0,ddof=1)+(nb-1)*np.nanvar(lb,0,ddof=1))/(na+nb-2))
            if np.any(pooled<=0):
                raise ValueError("Cohen's d needs positive pooled SD.")
            out = out/pooled
    else:
        raise ValueError(f"Unknown input {method!r}")
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite initial scores.")
    return out

