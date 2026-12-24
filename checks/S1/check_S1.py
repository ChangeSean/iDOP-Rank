"""Validate the S1 tables after extraction. Dependencies: Python 3, NumPy and pandas."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import json
from pathlib import Path
import numpy as np
import pandas as pd

def ids(text):
    return set(text.split('|')) if text else set()
def main():
    path=Path(__file__).resolve().parent
    prov=json.loads((path/'S1_provenance.json').read_text(encoding='utf-8'))
    tab=lambda k:pd.read_csv(path/('S1_'+k+'.csv'),keep_default_na=False)
    n=tab('networks')
    b=tab('blocks')
    ci=tab('contrasts')
    s=tab('summary')
    v=tab('inputs')
    N=prov['networks']
    np.testing.assert_array_equal(n.seed,np.arange(110000,118000))
    assert len(n)==N and ((n.block-1)==np.arange(N)//100).all()
    assert abs(sum(n.uniform_expectation)-prov['uniform_expected_hits'])<1e-6
    np.testing.assert_allclose([n.edge_precision.mean(),n.edge_recall.mean()],[prov['precision'],prov['recall']])
    true=n.true_low_nodes.map(ids)
    pool=n.pool.map(ids)
    assert (pool.map(len)==n.pool_size).all()
    truth_in_pool=np.array([len(e&t) for e,t in zip(pool,true)])
    np.testing.assert_array_equal(truth_in_pool,n.available_true_low)
    np.testing.assert_allclose(2*truth_in_pool/n.pool_size,n.uniform_expectation)
    for e,t,h,u in zip(pool,true,n.top_eight_effects.map(ids),n.fixed_hubs.map(ids)):
        assert len(h)==8 and t<=h and len(u)==6 and e.isdisjoint(u)
    def shared(x,y):
        return sum(len(a&b_) for a,b_ in zip(x,y))
    all_picks={};hits={};diff={}
    for tag in [c[:-6] for c in n if c.endswith('_picks')]:
        a=n[tag+'_picks'].map(ids)
        if not tag.endswith('degree_extension'):
            assert all(v<=p for v,p in zip(a,pool))
        assert a.map(len).eq(2).all()
        assert all(v.isdisjoint(u) for v,u in zip(a,n.fixed_hubs.map(ids)))
        hit=[p&t for p,t in zip(a,true)]
        all_picks[tag]=a;hits[tag]=hit
        if tag+'_hits' in n:np.testing.assert_array_equal([len(z) for z in hit],n[tag+'_hits'])
    for row in s.itertuples(index=False):
        G=row.scoring_graph
        tag=G+'_'+row.method
        mid=G+'_idop_rank'
        h=hits[tag];focus=hits[mid]
        agg=sum(map(len,h));common=shared(h,focus)
        assert (row.true_low_hits,row.shared_with_idop,row.idop_only,row.other_only)==(agg,common,sum(map(len,focus))-common,agg-common)
        assert row.slots==2*N==agg+row.other_hits+row.misses
        assert int(row.other_hits)==shared(all_picks[tag],n.top_eight_effects.map(ids))-agg
        if row.method!='degree_extension':
            assert shared(h,n[G+'_outside_both'].map(ids))==int(row.outside_both)
        d=n[mid+'_hits']-n[tag+'_hits']
        diff[G,row.method,'iDOP_minus_method']=d
        assert (row.idop_wins,row.ties,row.idop_losses)==((d>0).sum(),(d==0).sum(),(d<0).sum())
        if G=='inferred':np.testing.assert_array_equal(n.groupby('block')[tag+'_hits'].sum().values,b[tag+'_hits'])
    for row in v.itertuples(index=False):
        tag='inferred_'+row.method
        x=hits[tag]
        assert sum(map(len,x))==row.relative_hits
        for code,full in [('log','log'),('standard','standardized')]:
            oth=code+'_'+row.method
            y=hits[oth]
            n0=shared(x,y)
            assert sum(map(len,y))==getattr(row,full+'_hits')
            assert getattr(row,'shared_'+full+'_hits')==n0
            assert getattr(row,'relative_only_vs_'+full)==row.relative_hits-n0
            assert getattr(row,full+'_only_vs_relative')==sum(map(len,y))-n0
            assert getattr(row,'shared_'+full+'_picks')==shared(all_picks[tag],all_picks[oth])
            diff['inferred',row.method,'relative_minus_'+full]=np.array(list(map(len,x)))-np.array(list(map(len,y)))
    diff['inferred','uniform','iDOP_minus_method']=n.inferred_idop_rank_hits-n.uniform_expectation
    a=np.column_stack([diff[r.scoring_graph,r.method,r.contrast] for r in ci.itertuples()])
    np.testing.assert_allclose(a.mean(0),ci.diff_per_two,atol=1e-10)
    rng=np.random.default_rng(prov['bootstrap_seed'])
    reps=[]
    for _ in range(prov['bootstrap_draws']//100):
        draws=rng.integers(N,size=(100,N))
        w=np.array([np.bincount(v,minlength=N) for v in draws],float)
        reps.append(w@a/N)
    np.testing.assert_allclose(np.quantile(np.vstack(reps),[.025,.975],axis=0).T,ci[['lo','hi']],atol=1e-9)
    print('S1 verified. All per-network selections, hit totals, intersections, block counts and paired intervals agree.')
if __name__=='__main__':main()
