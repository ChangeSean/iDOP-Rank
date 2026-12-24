"""Reproduce the degree-preserving graph controls in S6_rewires.csv.

Extract this file, ranking.py and the S2 node and edge tables together.
Default behavior checks all 250 rewires per study against the supplied S6
table. Pass --write to regenerate that table, --quick for a short diagnostic,
or --workers N to limit parallelism. The code operates offline.
"""
import argparse
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import false_discovery_control
from ranking import graph, idop_rank

HERE=Path(__file__).resolve().parent
STUDIES=[('Natural isolates','yeast'),('ProCan','human')]
DRAWS=250

def read(name):
    return pd.read_csv(HERE/name,float_precision='round_trip',low_memory=False,
                       keep_default_na=False,na_values=[''])

def rewired(graph, rng):
    # Every successful switch exchanges two targets. It preserves each named
    # gene's in- and out-degree as well as the total number of directed edges.
    n=graph.shape[0]
    t,s=(v.astype(np.int64) for v in graph.nonzero())
    t=t.copy()
    m=len(t)
    edge=set((s*n+t).tolist())
    count=0
    needed=5*m
    attempts=0
    while count<needed:
        pairs=rng.integers(m,size=(min(needed-count+100,100000),2))
        for a,b in pairs.tolist():
            ta,tb=int(t[a]),int(t[b])
            sa,sb=int(s[a]),int(s[b])
            if sa==sb or ta==tb or sa==tb or sb==ta:
                continue
            newa,newb=sa*n+tb,sb*n+ta
            if newa in edge or newb in edge:
                continue
            edge.remove(sa*n+ta)
            edge.remove(sb*n+tb)
            edge.update([newa,newb])
            t[a],t[b]=tb,ta
            count+=1
            if count==needed:
                break
        attempts+=len(pairs)
        if attempts>100*needed:
            raise RuntimeError('Graph too constrained for the requested swaps')
    g=sparse.csr_matrix((np.ones(m,dtype=bool),(t,s)),shape=graph.shape)
    assert g.nnz==m and not g.diagonal().any()
    for axis in (0,1):
        np.testing.assert_array_equal(g.sum(axis=axis),graph.sum(axis=axis))
    return g

def init():
    global data
    data=[]
    matrix=read('S2_nodes.csv')
    for name,short in STUDIES:
        nodes=matrix.loc[matrix.study.eq(name)]
        a=nodes.pivot(index='context',columns='gene',values='p_relative').sort_index().sort_index(axis=1)
        eligible=nodes.loc[nodes.low & nodes.evaluable].sort_values(['context','gene'])
        r=eligible[['study','context','gene','symbol','idop_rank_position']].copy()
        r=r.rename(columns={'idop_rank_position':'new_rank'}).reset_index(drop=True)
        r['new_rank']=r.new_rank.astype(int)
        genes=sorted(r.gene.unique())
        ids=a.columns.get_indexer(genes)
        assert min(ids)>=0 and np.isfinite(a.values).all()
        np.testing.assert_array_equal(r.gene,np.tile(genes,len(a)))
        np.testing.assert_array_equal(r.context,np.repeat(a.index,len(genes)))
        r.insert(4,'quota',(len(ids)+9)//10)
        g=graph(a.columns,read('S2_edges_'+short+'.csv'))
        data.append((g,a.values,ids,r))

def one(job):
    study,seed=job
    g,inputs,ids,_=data[study]
    if seed:
        g=rewired(g,np.random.default_rng([736110,study,seed]))
    f=np.array([idop_rank(g,v)[0][ids] for v in inputs])
    order=np.argsort(-f,axis=1,kind='stable')
    ranks=np.argsort(order,axis=1,kind='stable')+1
    return ranks.ravel().astype('i2')

def summarize(r,draws):
    out=r.copy()
    out['median_rank']=np.median(draws,axis=0)
    out['selected']=(draws<=r.quota.values).sum(0)
    out['at_least_as_high']=(draws<=r.new_rank.values).sum(0)
    out['p']=(1+out.at_least_as_high)/(DRAWS+1)
    out['q']=false_discovery_control(out.p,method='bh')
    return out

def main():
    options=argparse.ArgumentParser(description=__doc__)
    mode=options.add_mutually_exclusive_group()
    mode.add_argument('--write',action='store_true')
    mode.add_argument('--quick',action='store_true')
    options.add_argument('--workers',type=int,default=min(6,os.cpu_count() or 1))
    cfg=options.parse_args()
    if not __debug__ or cfg.workers<1:
        options.error('Enable Python assertions and use a positive worker count.')
    init()
    name='S6_rewires.csv'
    reference=None if cfg.write else read(name)
    outputs=[]
    with ProcessPoolExecutor(max_workers=cfg.workers,initializer=init) as pool:
        for i,(_,_,_,r) in enumerate(data):
            seeds=[0,1,DRAWS] if cfg.quick else range(DRAWS+1)
            draws=np.stack(list(pool.map(one,[(i,k) for k in seeds],chunksize=2)))
            np.testing.assert_array_equal(draws[0],r.new_rank)
            if cfg.quick:
                # Check the supplied summaries and necessary bounds for two draws.
                x=reference.loc[reference.study.eq(STUDIES[i][0])].reset_index(drop=True)
                pd.testing.assert_frame_equal(x[list(r)],r,check_dtype=False)
                np.testing.assert_allclose(x.p,(1+x.at_least_as_high)/(DRAWS+1))
                np.testing.assert_allclose(x.q,false_discovery_control(x.p,method='bh'))
                for limit,counts in [(r.new_rank,x.at_least_as_high),(r.quota,x.selected)]:
                    seen=(draws[1:]<=limit.values).sum(0)
                    assert ((seen<=counts)&(counts<=seen+DRAWS-2)).all()
            else:
                outputs.append(summarize(r,draws[1:]))
            print(STUDIES[i][0],len(r),'rows,',len(seeds)-1,'rewires',flush=True)
    if cfg.quick:
        print('Short diagnostic passed. Run without --quick to reproduce all rewires.')
        return
    result=pd.concat(outputs,ignore_index=True)
    if cfg.write:
        result.to_csv(HERE/name,index=False)
        print('Wrote',name)
    else:
        pd.testing.assert_frame_equal(result,reference,check_dtype=False,rtol=1e-12,atol=1e-14)
        print('Verified',name,len(result),'rows')

if __name__=='__main__':
    main()
