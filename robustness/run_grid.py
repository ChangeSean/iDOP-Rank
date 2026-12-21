"""Factorial sensitivity study of the two supplementary positions. Run with Python 3.

Use the original 100 seeds first and an independent 200-seed replication.
The three training sizes are nested and balanced. Both panels use the same
noise multiplier and independent draws. No phenotype is passed to the scorer.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import warnings
import gzip
import sys
import time
from hashlib import sha256
import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix
from sklearn.linear_model import Lasso
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from ranking import scores

HERE=Path(__file__).resolve().parent
N=80
READOUTS=8
NAMES=np.array([f'g{n:03d}' for n in range(N)])
HASH=np.array([sha256(g.encode()).hexdigest() for g in NAMES])
LEVELS=(.5,1.,2.)
SIZES=(60,120,240)
def join(ix):
    return '|'.join(NAMES[list(ix)])

def system(rng, density_mult):
    module = rng.permutation(np.repeat(np.arange(4), N//4))
    prob = np.where(module[:, None] == module, .075, .015) * density_mult
    edges = rng.random((N, N)) < prob
    np.fill_diagonal(edges, False)
    order = rng.permutation(N)
    edges[np.roll(order, -1), order] = True
    weights = edges * rng.uniform(.35, 1.2, (N, N)) * np.where(rng.random((N, N)) < .3, -1., 1.)
    weights *= 2.8 / np.abs(weights).sum(axis=1, keepdims=True)
    bias = rng.normal(-.65, .45, N)
    reporters = np.sort(rng.choice(N, READOUTS, replace=False))
    eligible = ~np.isin(np.arange(N), reporters)
    drivers = rng.choice(np.flatnonzero(eligible), 10, replace=False)
    pulse = np.zeros(N)
    pulse[drivers] = rng.uniform(1.3, 2.3, len(drivers)) * np.where(rng.random(len(drivers)) < .2, -1., 1.)
    return weights, bias, pulse, reporters, eligible


def equilibrate(weights, bias, active):
    value = np.full(active.shape, .5) * active
    for _ in range(300):
        nxt = expit(bias + value @ weights.T) * active
        if np.max(np.abs(nxt-value)) < 1e-12:
            return nxt
        value = nxt
    raise RuntimeError("Pre-stress equilibrium failed to converge")


def trajectory(weights, bias, pulse, active, steps):
    baseline = equilibrate(weights, bias, active)
    value = baseline.copy()
    states = []
    for t in range(1, steps+1):
        new = expit(bias + value @ weights.T + (pulse if t <= 10 else 0.))
        value = (.45*value + .55*new) * active
        states.append(value.copy())
    return baseline, np.stack(states, axis=1)


def knockout_truth(weights, bias, pulse, reporters):
    active = np.vstack([np.ones(N), 1.-np.eye(N)])
    base, y = trajectory(weights, bias, pulse, active, 22)
    response = (y - base[:, None])[:, :, reporters].mean(axis=2)
    return np.sqrt(np.mean((response[1:] - response[0])**2, axis=1))


def draw(rng,w,b,pulse,n):
    # Preserve the exact sequence of operations from the archived benchmark.
    exposed=rng.permutation(np.repeat([False,True],n//2))
    shifts=rng.normal(0.,.13,(n,N))
    stim=pulse*np.exp(rng.normal(0.,.22,(n,N)))+rng.normal(0.,.13,(n,N))
    _,states=trajectory(w,b+shifts,stim*exposed[:,None],np.ones((n,N)),6)
    return states[:,-1],rng.normal(0.,.065,(n,N)),exposed

def panels(rng,w,b,pulse,n):
    base=draw(rng,w,b,pulse,n)
    extra=draw(rng,w,b,pulse,n)
    half=np.sort(np.concatenate([np.flatnonzero(base[2]==group)[:n//4] for group in (False,True)]))
    return [tuple(a[half] for a in base),base,tuple(np.concatenate(pair) for pair in zip(base,extra))]

def measured(data,noise):
    state,error,exposed=data
    return state*np.exp2(noise*error),exposed

def prior(data,noise):
    x,flag=measured(data,noise)
    return abs(np.log2(x[flag]).mean(0)-np.log2(x[~flag]).mean(0))

def infer(x):
    # Single-window iDOP selection. Nonzero support is unchanged by rescaling.
    z=(x-x.mean(axis=0))/x.std(axis=0,ddof=0)
    assert np.isfinite(z).all()
    each=np.arange(N)
    mat=np.zeros((N,N),bool)
    model=Lasso(alpha=.1,fit_intercept=True,max_iter=100000,tol=1e-5,selection='cyclic')
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        for i in each:
            other=each[each!=i]
            model.fit(z[:,other],z[:,i])
            mat[i,other]=model.coef_!=0.
    return mat

def degree(mat):
    return mat.sum(axis=0)+mat.sum(axis=1)

def evaluate(seed,den,n,noise,nt,A,B,mask,effects,p):
    # First select candidates using inferred topology, eligibility and input scores.
    graph=csr_matrix(B.astype(float))
    values,_,_=scores(graph,p)
    d=degree(B)
    can=np.flatnonzero(mask)
    ordered=can[np.lexsort((HASH[can],-d[can]))]
    hubs=ordered[:6]
    pool=ordered[6:][d[ordered[6:]]<=np.median(d)]
    assert len(pool)>=2 and len(can)==72
    picks={'degree_in_pool':pool[:2],'degree_extension':ordered[6:8]}
    for name,v in values.items():
        if name!='degree':
            picks[name]=pool[np.lexsort((HASH[pool],-v[pool]))[:2]]
    pr=values['pagerank']
    outside=(d<d[pool[1]]) & (pr<np.sort(pr[pool])[-2])
    # Only at the evaluation stage use the generating graph and the KO effects.
    td=degree(A)
    label=np.zeros(N,bool)
    label[can[np.argsort(-effects[can],kind='stable')[:8]]]=True
    actual=td<=np.median(td)
    target=actual&label
    overlap=(A&B).sum()
    op=pool[outside[pool]]
    row=dict(seed=seed,series='original' if seed<100 else 'replication',
             fit_n=n,score_n=nt,density_mult=den,noise_mult=noise,log2_sigma=noise*.065,
             generated_edges=A.sum(),density=A.sum()/(N*(N-1)),inferred_edges=B.sum(),
             edge_precision=overlap/max(B.sum(),1),edge_recall=overlap/A.sum(),
             true_median= np.median(td),inferred_median=np.median(d),hub_ids=join(hubs),
             n_pool=len(pool),n_true_low=actual[can].sum(),possible_hits=target.sum(),
             available=target[pool].sum(),max_recoverable=min(2,target[pool].sum()),
             expected_random=2*target[pool].mean(),pool_outside=len(op),
             expected_random_outside=2*(target&outside)[pool].mean(),
             true_low_hit_ids=join(np.flatnonzero(target)),pool_ids=join(pool),
             eligible_hit_ids=join(np.flatnonzero(label)))
    f=picks['idop_rank']
    row['outside_n']=outside[f].sum()
    row['outside_hits']=(outside&target)[f].sum()
    row['outside_ids']=join(f[(outside&target)[f]])
    row['matched_expected_outside']=outside[f].sum()*target[op].mean() if len(op) else 0.
    fh=set(f[target[f]])
    for name,z in picks.items():
        hits=z[target[z]]
        assert len(set(z))==2 and not set(z)&set(hubs)
        row[name]=len(hits)
        row[name+'_ids']=join(z)
        row[name+'_hit_ids']=join(hits)
        row[name+'_all_hits']=label[z].sum()
        row[name+'_shared']=len(fh.intersection(hits))
    row['joint_missed']=len(fh-set(picks['degree_in_pool'])-set(picks['pagerank']))
    row['idop_rank_actual_low']=int(actual[f].sum())
    return row

def run_seed(seed):
    rows=[]
    true_graphs=[]; learned=[]; ko=[]; eligible=[]; priors=[]
    with threadpool_limits(limits=1):
        for den in LEVELS:
            rng=np.random.default_rng(np.random.SeedSequence([71943,seed]).spawn(4)[0])
            w,b,pulse,reporters,mask=system(rng,den)
            true=w!=0
            effects=knockout_truth(w,b,pulse,reporters)
            true_graphs.append(np.packbits(true))
            ko.append(effects)
            eligible.append(mask)
            a,c=np.random.SeedSequence([9137208,seed]).spawn(2)
            train=panels(np.random.default_rng(a),w,b,pulse,120)
            contrast=panels(np.random.default_rng(c),w,b,pulse,48)
            for j,n in enumerate(SIZES):
                for noise in LEVELS:
                    X,g=measured(train[j],noise)
                    assert X.shape==(n,N) and g.sum()==n//2
                    B=infer(X)
                    learned.append(np.packbits(B))
                    for k in ([1] if j==1 else [1,j]):
                        p=prior(contrast[k],noise)
                        row=evaluate(seed,den,n,noise,len(contrast[k][2]),true,B,mask,effects,p)
                        rows.append(row)
                        priors.append(p)
    assert len(rows)==45
    return rows,(np.array(true_graphs),np.array(learned),np.array(ko),np.array(eligible),np.array(priors))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--first',type=int,default=0)
    parser.add_argument('--stop',type=int,default=300)
    parser.add_argument('--prefix',default='study')
    a=parser.parse_args()
    start=time.perf_counter()
    log=HERE/(a.prefix+'.log')
    def message(s):
        x=f'{time.perf_counter()-start:.1f}s {s}'
        print(x,flush=True)
        with log.open('a',encoding='utf8') as stream: print(x,file=stream)
    log.write_text('',encoding='utf8')
    message(f'Seeds {a.first} to {a.stop-1}, {a.workers} workers')
    matrices=[]
    with gzip.open(HERE/(a.prefix+'_trials.csv.gz'),'wt',encoding='utf8',newline='') as f:
        with ProcessPoolExecutor(max_workers=a.workers) as workers:
            for ix,(rows,mats) in enumerate(workers.map(run_seed,range(a.first,a.stop))):
                if ix==0:
                    wr=csv.DictWriter(f,fieldnames=list(rows[0]))
                    wr.writeheader()
                wr.writerows(rows)
                matrices.append(mats)
                if (ix+1)%10==0 or ix==0:
                    f.flush()
                    message(f'{ix+1} seed families, {(ix+1)*27} fitted graphs')
    data=dict(zip(['generating_bits','inferred_bits','effects','eligible','priors'],map(np.stack,zip(*matrices))))
    np.savez_compressed(HERE/(a.prefix+'_arrays.npz'),seed=np.arange(a.first,a.stop),**data)
    message('Done')
if __name__=='__main__':
    main()
