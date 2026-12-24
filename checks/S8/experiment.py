from generator import (np, N, HASH, system, measured, draw, infer, degree, knockout_truth,
                       threadpool_limits, csr_matrix, scores, Path)
from scipy.special import stdtr
from concurrent.futures import ProcessPoolExecutor
import sys, time, json
import pandas as pd
BASE=Path(__file__).resolve().parent/'replay'
METHODS=['idop','ppr','undirected','zero']
BASE_NAMES='delta_log cohen_log p_log cor_log cv median_log robust_log auc lfc_means cohen_raw half_sd moderated delta_sq delta_sqrt delta_raw'.split()
NAMES=BASE_NAMES+['raw_rescaled']
def statistics(x,flag):
    L=np.log2(x); a=L[flag]; b=L[~flag]
    n=len(a); assert n==len(b)
    delta=a.mean(0)-b.mean(0)
    z=abs(delta)
    v=(a.var(0,ddof=1)+b.var(0,ddof=1))/2
    sd=np.sqrt(v)
    d=z/sd
    t=d*np.sqrt(n/2)
    p=-np.log10(2*stdtr(2*n-2,-t))
    corr=t/np.sqrt(t*t+2*n-2)
    cv=x.std(0,ddof=1)/x.mean(0)
    u,m=np.median(a,0),np.median(b,0)
    mad=1.4826*np.sqrt((np.median(abs(a-u),0)**2+np.median(abs(b-m),0)**2)/2)
    rank=np.argsort(L,axis=0).argsort(axis=0)
    auc=abs(2*(rank[flag].sum(0)-n*(n-1)/2)/(n*n)-1)
    ra=x[flag]; rb=x[~flag]
    raw=abs(ra.mean(0)-rb.mean(0))
    raw_d=raw/np.sqrt((ra.var(0,ddof=1)+rb.var(0,ddof=1))/2)
    lfc=abs(np.log2(ra.mean(0)/rb.mean(0)))
    moderated=z/np.sqrt(((2*n-2)*v+10*np.median(v))/(2*n-2+10))
    return np.stack([z,d,p,corr,cv,abs(u-m),abs(u-m)/mad,auc,lfc,raw_d,z/np.sqrt(sd),moderated,z*z,np.sqrt(z),raw],axis=1)
def solve(B,P):
    # Each column is an independent initial vector. Batch the scalar objective.
    assert np.isfinite(P).all() and P.min()>=0 and (P.sum(0)>0).all()
    p=P/P.sum(0)
    i,j=np.where(B)
    k=np.arange(i.size)
    D=csr_matrix((np.r_[np.ones(i.size),-np.ones(i.size)],(np.r_[j,i],np.r_[k,k])),shape=(N,len(i)))
    L=1+.2*degree(B).max()
    mom=(np.sqrt(L)-1)/(np.sqrt(L)+1)
    x=y=p.copy()
    for _ in range(1000):
        grad=y-p+.1*(D@np.maximum(y[j]-y[i],0))
        if np.abs(grad).max()<2e-13:break
        nx=y-grad/L
        y=nx+mom*(nx-x);x=nx
    else:raise ArithmeticError()
    assert abs(y.sum(0)-1).max()<1e-10
    U=(B|B.T).astype(float)
    sym=np.linalg.solve(np.eye(N)+.1*(np.diag(U.sum(0))-U),p)
    out=B.sum(0)
    kernel=csr_matrix(B/np.maximum(out,1.))
    pr=p.copy()
    for _ in range(2000):
        tmp=.85*(kernel@pr)+p*(.15+.85*pr[out==0].sum(0))
        if abs(tmp-pr).max()<1e-15:break
        pr=tmp
    else:raise ArithmeticError()
    return np.stack([y,tmp,sym,p],axis=2)
def linear_draw(rng,W,b,pulse,n):
    exposed=rng.permutation(np.repeat([False,True],n//2))
    shifts=rng.normal(0.,.13,(n,N))
    stim=pulse*np.exp(rng.normal(0.,.22,(n,N)))+rng.normal(0.,.13,(n,N))
    z=np.linalg.solve(np.eye(N)-W,(b+shifts+stim*exposed[:,None]).T).T
    return np.exp2(z+rng.normal(0.,.065,(n,N))),exposed
def observation(seed,linear=False,nested=False):
    rng=np.random.default_rng(np.random.SeedSequence([71943,seed]).spawn(4)[0])
    w,b,pulse,reporters,eligible=system(rng,1.)
    a,c=np.random.SeedSequence([9137208,seed]).spawn(2)
    ctr=np.random.default_rng(c);fit=np.random.default_rng(a)
    if linear:
        w=w*(.7/2.8)
        X,_=linear_draw(fit,w,b,pulse,120)
        x,z=linear_draw(ctr,w,b,pulse,48)
    else:
        X,_=measured(draw(fit,w,b,pulse,120),1.)
        x,z=measured(draw(ctr,w,b,pulse,48),1.)
    if nested:
        x2,z2=measured(draw(ctr,w,b,pulse,48),1.)
        idx=np.sort(np.r_[np.where(z)[0][:12],np.where(~z)[0][:12]])
        panels=[(x[idx],z[idx]),(x,z),(np.vstack([x,x2]),np.r_[z,z2])]
    else:panels=[(x,z)]
    return w,b,pulse,reporters,eligible,X,panels
def gettruth(w,b,pulse,reporters,eligible,linear):
    if linear:
        R=np.linalg.inv(np.eye(N)-w)
        effect=abs(R[reporters].mean(0)*(R@pulse)/R.diagonal())
    else:effect=knockout_truth(w,b,pulse,reporters)
    can=np.flatnonzero(eligible)
    t=np.zeros(N,bool); t[can[np.argsort(-effect[can],kind='stable')[:8]]]=True
    d=degree(w!=0)
    return t&(d<=np.median(d))
def eligible_pool(B,eligible):
    can=np.flatnonzero(eligible);d=degree(B)
    order=can[np.lexsort((HASH[can],-d[can]))][6:]
    ids=order[d[order]<=np.median(d)]
    assert len(ids)>=2
    return ids
def rank(B,p,ids,check=False):
    out=solve(B,p)
    if check:
        for j,x in enumerate(p.T):
            r,_,_=scores(csr_matrix(B.astype(float)),x)
            for k,m in enumerate(['idop_rank','ppr','symmetric']):
                np.testing.assert_allclose(out[:,j,k],r[m]/r[m].sum(),atol=1e-9,rtol=1e-8)
    hh=np.broadcast_to(HASH[ids,None,None],out[ids].shape)
    ix=np.lexsort((hh,-out[ids]),axis=0)[:2]
    return ids[ix].transpose(1,2,0).astype('u1')
def prior(x,z,seed):
    base=statistics(x,z)
    mult=np.exp2(np.random.default_rng([39101,seed]).normal(size=N))
    return np.column_stack([base,base[:,-1]*mult])
def one(arg):
    seed,mode=arg
    linear=mode=='linear'; nested=mode=='size'
    w,b,pulse,reporters,eligible,X,panels=observation(seed,linear,nested)
    B=infer(X)
    ids=eligible_pool(B,eligible)
    picks=np.array([rank(B,prior(x,z,seed),ids,seed%1000==0) for x,z in panels])
    truth=gettruth(w,b,pulse,reporters,eligible,linear)
    return picks,truth,np.isin(np.arange(N),ids),np.packbits(B,axis=-1)
def init():
    global limit
    limit=threadpool_limits(limits=1)
def save(mode,seed,picks,truth,pool,arcs,names,folder=BASE):
    assert picks.shape==(len(seed),3 if mode=='size' else 1,len(names),4,2)
    assert np.all(picks[...,0]!=picks[...,1])
    ix=np.arange(len(seed))[:,None,None,None,None]
    assert np.all(pool[ix,picks])
    hits=truth[ix,picks].sum(-1)
    np.savez_compressed(folder/(mode+'.npz'),seed=seed,picks=picks,truth=truth,pool=pool,arcs=arcs,names=names,methods=METHODS,hits=hits.astype('u1'))
    print(mode,hits.sum(0)[:,:3],flush=True)
def run(mode,names=NAMES,fn=one,workers=8,folder=BASE):
    a,n={'screen':(50000,5000),'test':(110000,8000),'linear':(120000,2000),'size':(130000,1500)}[mode]
    seeds=np.arange(a,a+n)
    t=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers,initializer=init) as executor:
        out=[]
        for i,v in enumerate(executor.map(fn,((int(s),mode) for s in seeds),chunksize=7)):
            out.append(v)
            if (i+1)%500==0:print(mode,i+1,round(time.perf_counter()-t,1),flush=True)
    save(mode,seeds,*[np.stack(v) for v in zip(*out)],names,folder)
if __name__=='__main__':
    init()
    BASE.mkdir(exist_ok=True)
    for m in sys.argv[1:]:run(m)
