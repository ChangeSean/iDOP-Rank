"""Re-score the saved simulation and empirical pools. See S10/README.md."""
import argparse, os
from pathlib import Path
from hashlib import sha256
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

MAIN=['iDOP-Rank','Input','PPR','RL']
ALT=['nRL','NP','RWR','DADA-C']
M=MAIN+ALT
OVERLAP_ORDER=['iDOP-Rank','RL','Input','nRL','NP','RWR','PPR','DADA-C']
HASH=np.array([sha256(f'g{i:03d}'.encode()).hexdigest() for i in range(80)])

def new_ranks(adj,p,pool,tiebreak):
    """On the full undirected union compute continuous-prior comparisons.
    All ranks are one-based. Each candidate set is fixed before re-ranking.
    """
    W=np.logical_or(adj,adj.T).astype(float)
    assert np.all(p>=0) and p.sum()>0 and not np.any(np.diag(W))
    n=len(p)
    d=W.sum(1)
    # Isolates have a self-transition. This leaves the signal fixed there.
    k=np.flatnonzero(d==0)
    W[k,k]=1.
    den=np.maximum(1.,d)
    rt=np.sqrt(den)
    S=W/rt[:,None]/rt[None,:]
    I=np.eye(n)
    # Normalized regularization at matched lambda and propagation at matched restart.
    prior=p/p.sum()
    nrl=solve(1.1*I-.1*S,prior,assume_a='pos',check_finite=False)
    rhs=np.column_stack((prior,prior/rt))
    y=solve(I-.7*S,.3*rhs,assume_a='pos',check_finite=False)
    np_score=y[:,0]
    walk=rt*y[:,1]
    # K=WD^-1 is similar to S, and the restart distribution is the same for NP and RWR.
    assert np.max(abs(nrl+.1*(nrl-S@nrl)-prior))<1e-10
    assert np.max(abs(np_score-.7*(S@np_score)-.3*prior))<1e-10
    assert np.max(abs(walk-.7*(W@(walk/den))-.3*prior))<1e-10
    assert abs(walk.sum()-1)<1e-10
    # No-restart stationary mass in each component. Uniform initial mass.
    _,c=connected_components(W,directed=False)
    pi=(np.bincount(c)[c]/n)*den/np.bincount(c,weights=den)[c]
    assert np.max(abs(W@(pi/den)-pi))<1e-10 and abs(pi.sum()-1)<1e-10
    ec=np.log(walk/pi)
    def ordinal(score):
        pos=np.lexsort((tiebreak[pool],-score[pool]))
        return np.argsort(pos)+1
    ranks={name:ordinal(score) for name,score in zip(ALT[:3],(nrl,np_score,walk))}
    high=d[pool]>d.mean()
    # The centrality-adjusted order is an internal component of DADA-C.
    raw,adjrank=ranks['RWR'],ordinal(ec)
    first=np.where(high,raw,adjrank)
    other=np.where(high,adjrank,raw)
    ranks['DADA-C']=np.argsort(np.lexsort((tiebreak[pool],other,first)))+1
    return ranks,c.max()+1,len(k)


def hit_overlap(seed, ids, hit):
    """Jaccard coefficients of true hit identities across the inferred Modular trials."""
    groups=[]
    for name in OVERLAP_ORDER:
        j=M.index(name)
        trial,slot=np.where(hit[:,j])
        groups.append(set(zip(seed[trial],ids[trial,j,slot])))
    values=[[len(a & b)/len(a | b) for b in groups] for a in groups]
    return pd.DataFrame(values,index=OVERLAP_ORDER,columns=OVERLAP_ORDER)

def paired(study,outcome,scores):
    """Seeded whole-network percentile intervals. Common draw indices for all columns."""
    x=scores.astype(np.int32)
    n=len(x)
    assert n==8000
    d=x[:,[0]]-x
    rng=np.random.default_rng(1989)
    boot=np.empty((10000,len(M)))
    for start in range(0,10000,100):
        ix=rng.integers(n,size=(100,n))
        boot[start:start+100]=np.stack([np.bincount(row,minlength=n) for row in ix])@d/(n/100)
    l,h=np.quantile(boot,[.025,.975],axis=0)
    return pd.DataFrame(dict(panel=study,endpoint=outcome,method=M,hits=x.sum(0),places=2*n,
        per_200=x.mean(0)*100,difference=d.sum(0),gain_per_200=d.mean(0)*100,
        pointwise_lo=l,pointwise_hi=h,more=(d>0).sum(0),fewer=(d<0).sum(0),ties=(d==0).sum(0)))

def index_set(s):
    return [int(i.lstrip('g')) for i in s.split('|') if i]

def simulate(t,cache,out,tree):
    with np.load(cache/('tree_cache.npz' if tree else 'simulation_cache.npz')) as f:
        seed=f['seed']
        A,G,priors=f['A'],f['G'],f['p']
        if tree:
            can,truth=f['can'],f['truth']
    if tree:
        z=pd.read_csv(t/'S9/S9_confirmation_trials.csv.gz',keep_default_na=False)
    else:
        z=pd.read_csv(t/'S1/S1_networks.csv',keep_default_na=False)
        with np.load(t/'S8/S8_test.npz') as f:
            truth=f['truth'].astype(bool)
            original=f['picks'][:,0,list(f['names']).index('rel_control')][:,[0,3,1,2],:]
            pools=f['pool']
            assert np.array_equal(A,np.unpackbits(f['arcs'],axis=-1))
    assert np.array_equal(seed,z.seed) and A.shape==(8000,80,80)
    metrics=[]
    data={}
    for regime,B in [('inferred',A),('supplied',G)]:
        prefix=('Tree_' if tree else 'Modular_')+regime
        ids=np.empty((len(seed),len(M),2),np.int16)
        comp=np.zeros((len(seed),80),bool)
        ncomp=np.zeros(len(seed),np.int16)
        niso=np.zeros_like(ncomp)
        if tree:
            key='sup_sup' if regime=='supplied' else 'inf_inf'
            for j,method in enumerate(('idop_rank','input','ppr','symmetric')):
                ids[:,j,:]=np.array([index_set(v) for v in z[key+'_'+method+'_ids']])
        else:
            ids[:,:4]=original
            if regime=='supplied':
                for j,method in [(0,'idop_rank'),(2,'ppr'),(3,'symmetric')]:
                    ids[:,j,:]=np.array([index_set(v) for v in z['generating_'+method+'_picks']])
            else:
                for i,s in enumerate(z.inferred_outside_both):
                    comp[i,index_set(s)]=True
        for i,mat in enumerate(B):
            if tree:
                deg=mat.sum(0)+mat.sum(1)
                can_i=np.flatnonzero(can[i])
                rest=can_i[np.lexsort((HASH[can_i],-deg[can_i]))][6:]
                pool=rest[deg[rest]<=np.median(deg)]
            else:
                pool=np.flatnonzero(pools[i])
            r,ncomp[i],niso[i]=new_ranks(mat,priors[i],pool,HASH)
            for j,m in enumerate(ALT,start=4):
                ids[i,j]=pool[np.argsort(r[m])[:2]]
            assert np.isin(ids[i],pool).all()
        assert np.all(ids[:,:,0]!=ids[:,:,1])
        hit=truth[np.arange(len(seed))[:,None,None],ids]
        print(prefix,'Disconnected:',sum(ncomp>1),'Isolates:',niso.sum(),flush=True)
        if tree:
            for j,m in enumerate(('idop_rank','input','ppr','symmetric')):
                np.testing.assert_array_equal(hit[:,j].sum(-1),z[key+'_'+m])
        else:
            assert hit[:,0].sum()==(3966 if regime=='inferred' else int(z.generating_idop_rank_hits.sum()))
        metrics.append(paired(prefix,'all',hit.sum(-1)))
        if not tree and regime=='inferred':
            hit_overlap(seed,ids,hit).to_csv(out/'Hit_overlap.csv',float_format='%.8f')
            hc=hit&comp[np.arange(len(seed))[:,None,None],ids]
            np.testing.assert_array_equal(hc[:,:4].sum((0,2)),[3763,3712,3621,3758])
            metrics.append(paired(prefix,'complementary',hc.sum(-1)))
            data['outside_both']=comp
        data[regime+'_ids']=ids
        data[regime+'_components']=ncomp
        data[regime+'_isolates']=niso
    study='tree' if tree else 'modular'
    np.savez_compressed(out/f'S10_{study}_picks.npz',seed=seed,methods=np.array(M),truth=truth,**data)
    summary=pd.concat(metrics,ignore_index=True)
    summary.to_csv(out/f'S10_{study}.csv',float_format='%.6g',index=False)
    print(summary[['panel','endpoint','method','hits','gain_per_200','pointwise_lo','pointwise_hi']].to_string(index=False),flush=True)

def empirical(t,out):
    d=t/'S2-S6'
    frame=pd.read_csv(d/'S2_nodes.csv',low_memory=False,float_precision='round_trip',dtype={'gene':str})
    rows=[]
    for (study,context),tab in frame.groupby(['study','context']):
        q=tab.set_index('gene').sort_index()
        yeast=study=='Natural isolates'
        k=47 if yeast else 93
        edges=pd.read_csv(d/('S2_edges_yeast.csv' if yeast else 'S2_edges_human.csv'),dtype=str)
        A=np.zeros((len(q),len(q)),bool)
        t0=q.index.get_indexer(edges.target)
        s=q.index.get_indexer(edges.source)
        assert t0.min()>=0 and s.min()>=0
        A[t0,s]=True
        np.testing.assert_array_equal(A.sum(1)+A.sum(0),q.degree)
        pool=np.flatnonzero(q.low&q.evaluable)
        assert len(pool)==(461 if yeast else 927)
        ranks,nc,ni=new_ranks(A,q.p_relative.to_numpy(),pool,q.index.to_numpy())
        assert nc==1 and ni==0
        v=q.iloc[pool].reset_index()
        u=v[['study','context','gene','symbol','hit','degree_best','pagerank_best']].copy()
        u['quota']=k
        u['outside_both']=(v.degree_best>k)&(v.pagerank_best>k)
        for label,col in zip(MAIN,['idop_rank_position','relative_input_rank','ppr_rank','symmetric_rank']):
            u[label]=v[col].astype(int)
        for label in ALT:
            u[label]=ranks[label]
        for label in M:
            np.testing.assert_array_equal(sorted(u[label]),np.arange(1,len(pool)+1))
        rows.append(u)
    ranks=pd.concat(rows,ignore_index=True)
    ranks.to_csv(out/'S10_empirical_ranks.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    result=[]
    for study,df in ranks.groupby('study'):
        for c,v in [('All',df),*df.groupby('context')]:
            for m in M:
                sel=v[m].le(v.quota)
                hits=v[sel&v.hit]
                extra=hits[hits.outside_both]
                names=lambda f:'|'.join(f.context+' / '+f.symbol)
                result.append(dict(study=study,context=c,method=m,places=sel.sum(),hits=len(hits),
                               complementary=len(extra),names=names(hits),outside_ids=names(extra)))
    emp=pd.DataFrame(result)
    emp.to_csv(out/'S10_empirical.csv',index=False)
    print(emp[emp.context=='All'].iloc[:,:6].to_string(index=False))
    print(ranks[((ranks.context=='Head and Neck')&ranks.symbol.isin(['CRKL','CCT4']))|
                ((ranks.context=='Lymphoid')&(ranks.symbol=='CYC1'))|
                ((ranks.study=='Natural isolates')&(ranks.symbol=='TSA2'))].to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables',type=Path,required=True)
    parser.add_argument('--cache',type=Path,default=Path('.'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--panel',choices=['all','modular','tree','empirical'],default='all')
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if a.panel in ('all','modular'): simulate(a.tables,a.cache,a.out,False)
        if a.panel in ('all','tree'): simulate(a.tables,a.cache,a.out,True)
        if a.panel in ('all','empirical'): empirical(a.tables,a.out)
