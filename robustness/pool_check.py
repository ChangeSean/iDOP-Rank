"""Exploratory diagnostic: cross the graph defining eligibility with the graph used to score.

Each family has a common independent 48-specimen score panel and shares
the generating graph, KO labels and measured contrast across training sizes.
The diagonal is checked against the full study for every family and cell.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np, pandas as pd
from pathlib import Path
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from ranking import idop_rank
from hashlib import sha256

base=Path(__file__).resolve().parent
h=np.array([sha256(f'g{i:03d}'.encode()).hexdigest() for i in range(80)])
def arr(x):
    return np.array([int(i[1:]) for i in x.split('|') if i],dtype=int)
def main():
    src=pd.read_csv(base/'study_trials.csv.gz',keep_default_na=False)
    saved=dict(np.load(base/'study_arrays.npz'))
    rows=[]
    study=src[src.score_n==48].copy()
    ix=src.index % 45
    study['prior_index']=ix[study.index]
    assert np.array_equal(saved['seed'],np.arange(300))
    study['graph_index']=study.groupby('seed').cumcount()
    for (i,d,z),df in study.groupby(['seed','density_mult','noise_mult']):
        assert df.true_low_hit_ids.nunique()==1
        y=np.zeros(80,bool)
        y[arr(df.true_low_hit_ids.iloc[0])]=True
        pools={r.fit_n:arr(r.pool_ids) for r in df.itertuples()}
        for r in df.itertuples():
            g=np.unpackbits(saved['inferred_bits'][i,r.graph_index]).reshape(80,80)
            p=saved['priors'][i,r.prior_index]
            if r.fit_n==60: ref=p
            else: np.testing.assert_array_equal(ref,p)
            scores=idop_rank(csr_matrix(g.astype(float)),p)[0]
            for size,pool in pools.items():
                sel=pool[np.lexsort((h[pool],-scores[pool]))[:2]]
                if size==r.fit_n:
                    np.testing.assert_array_equal(arr(r.idop_rank_ids),sel)
                    assert y[sel].sum()==r.idop_rank
                rows.append([i,r.series,d,z,r.fit_n,size,y[sel].sum(),y[pool].sum()])
    result=pd.DataFrame(rows,columns=['seed','series','density_mult','noise_mult','scoring_n','pool_n','hits','available'])
    result.to_csv(base/'pool_cross_trials.csv.gz',index=False)
    summ=[];diagnostics=[]
    for phase,part in result.groupby('series'):
        m=part.groupby(['seed','pool_n','scoring_n']).hits.mean().unstack(['pool_n','scoring_n'])
        n=len(m)
        draws=np.random.default_rng(96483).integers(n,size=(5000,n))
        def stats(x):
            v=x.to_numpy()
            lo,hi=np.quantile(v[draws].mean(axis=1),[.025,.975])
            return v.mean(),lo,hi
        for keys in m:
            summ.append([phase,*keys,n,*stats(m[keys])])
        # Average both orderings of changing eligibility and changing the scoring graph.
        path1=m[240,120]-m[120,120]
        path2=m[240,240]-m[120,240]
        diff=m[240,240]-m[120,120]
        for label,v in [('total_change',diff),('scoring_at_120_pool',m[120,240]-m[120,120]),
                        ('pool_at_120_graph',path1),('pool_at_240_graph',path2),
                        ('pool_mean_two_orders',(path1+path2)/2),
                        ('scoring_mean_two_orders',diff-(path1+path2)/2)]:
            diagnostics.append([phase,label,n,*stats(v)])
    summary=pd.DataFrame(summ,columns=['series','pool_n','scoring_n','seeds','mean_hits','lo','hi'])
    summary.to_csv(base/'pool_cross.csv',index=False,float_format='%.9g')
    out=pd.DataFrame(diagnostics,columns=['series','contrast','seeds','change','lo','hi'])
    out.to_csv(base/'pool_decomposition.csv',index=False,float_format='%.9g')
    print(summary.round(4).to_string(index=False));print(out.round(4).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
