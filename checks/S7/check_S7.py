"""Check per-setting and overall hit totals and family bootstrap intervals in S7."""
from pathlib import Path
import os
for t in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[t]='1'
import numpy as np
import pandas as pd
from scipy.stats import binom
import json
P=Path(__file__).resolve().parent
d=pd.read_csv(P/'S7_trials.csv',keep_default_na=False)
m=json.loads((P/'S7_provenance.json').read_text(encoding='utf8'))
settings=pd.read_csv(P/'S7_settings.csv')
factors=pd.read_csv(P/'S7_factors.csv')
comparisons=pd.read_csv(P/'S7_comparisons.csv')
keys=['density_mult','fit_n','noise_mult']
assert d.score_n.eq(48).all() and len(d)==m['evaluations']==13500
assert not d.duplicated(['seed']+keys).any()
assert (d.groupby('seed').size()==27).all()
assert (d.groupby(keys).size()==500).all()
assert d.seed.nunique()==m['seed_families']==500
def ids(v):return set(v.split('|')) if v else set()
methods=['idop_rank','degree_in_pool','pagerank','ppr','symmetric','degree_extension']
for row in d.itertuples():
    t,p,h=ids(row.true_low_hit_ids),ids(row.pool_ids),ids(row.hub_ids)
    assert len(t&p)==row.available and len(p)==row.n_pool and len(h)==6 and not p&h
    for k in methods:
        sels=ids(getattr(row,k+'_ids'))
        assert len(sels)==2 and not sels&h and (k=='degree_extension' or sels<=p)
        assert len(t&sels)==getattr(row,k) and t&sels==ids(getattr(row,k+'_hit_ids'))
        assert len(t&sels&ids(row.idop_rank_ids))==getattr(row,k+'_shared')
    assert ids(row.outside_ids)<=ids(row.idop_rank_hit_ids) and len(ids(row.outside_ids))==row.outside_hits
resamp=np.random.default_rng(m['bootstrap_seed']).integers(500,size=(5000,500))
w=np.array([np.bincount(a,minlength=500) for a in resamp],dtype=float)/500
def check(a,b,cols):
    np.testing.assert_allclose([b[c] for c in cols],[a.mean(),*np.quantile(w@a,[.025,.975])],rtol=1.e-8,atol=1.e-9)
def group(x,row):
    g=x.groupby('seed')[methods].mean()*100
    assert len(g)==500
    for key in methods:
        for col,vals in [(key,g[key]),('vs_'+key,g.idop_rank-g[key])]:
            if col=='vs_idop_rank':continue
            check(vals.to_numpy(),row,[col+s for s in ('_200','_lo','_hi')])
def prob(v):
    a=int(np.count_nonzero(abs(v)==1));b=int(np.count_nonzero(abs(v)==2))
    m=np.zeros(2*b+1)
    m[::2]=binom.pmf(np.arange(b+1),b,.5)
    f=np.convolve(m,binom.pmf(np.arange(a+1),a,.5))
    return min(1.,f[abs(2*np.arange(len(f))-a-2*b)>=abs(sum(v))].sum())
p=[];adj=[]
for _,r in settings.iterrows():
    sel=d[(d[keys]==r[keys]).all(axis=1)]
    group(sel,r)
    for key in ['ppr','symmetric']:
        v=prob(sel.idop_rank-sel[key])
        np.testing.assert_allclose(v,r['vs_'+key+'_perm_p'])
        p.append(v);adj.append(r['vs_'+key+'_holm_p'])
rank=np.argsort(p)
np.testing.assert_allclose(np.minimum(1,np.maximum.accumulate(np.array(p)[rank]*np.arange(len(p),0,-1))),np.array(adj)[rank])
for _,r in factors.iterrows():
    group(d if r.factor=='all' else d[d[r.factor]==r.level],r)
for _,row in comparisons.iterrows():
    col='outside_minus_matched' if row.comparator=='outside_minus_matched' else 'vs_'+row.comparator
    v=settings[col+'_sum'].to_numpy()
    assert ((v>1e-8).sum(),(abs(v)<=1e-8).sum(),(v< -1e-8).sum())==(row.win,row.tie,row.loss)
print('S7 cohort, methods, paired bootstrap intervals and Holm-adjusted comparisons verified.')
