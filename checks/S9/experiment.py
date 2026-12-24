"""Original pool selection and worker initialization used by Table S9."""
from generator import np, HASH, degree, threadpool_limits

def eligible_pool(B,eligible):
    can=np.flatnonzero(eligible);d=degree(B)
    order=can[np.lexsort((HASH[can],-d[can]))][6:]
    ids=order[d[order]<=np.median(d)]
    assert len(ids)>=2
    return ids

def init():
    global limit
    limit=threadpool_limits(limits=1)
