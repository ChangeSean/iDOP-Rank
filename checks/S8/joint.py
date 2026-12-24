from experiment import *
CUSTOM='split_log split_raw denoise_log denoise_raw lower1se residual excess budget_log budget_d budget_raw local_ratio rel_control control_sd wasserstein sd_scaled'.split()
SCALE=['delta_raw','split_raw','denoise_raw','budget_raw','sd_scaled']
EXTRA=[s+'_rescaled' for s in SCALE[1:]]
ALL=NAMES+CUSTOM+EXTRA
def custom(x,z,seed,X,B,base,report=False):
    n=len(x)//2
    L=np.log2(x)
    a=L[z];b=L[~z]
    c=x[z];d=x[~z]
    g=base[:,0];raw=base[:,14]
    se2=(a.var(0,ddof=1)+b.var(0,ddof=1))/n
    se2r=(c.var(0,ddof=1)+d.var(0,ddof=1))/n
    rng=np.random.default_rng([19721,seed])
    def halves(u):
        order=np.argsort(rng.random((16,n)),axis=1)
        h=u[order[:,:n//2]].mean(1)
        return h,2*u.mean(0)-h
    a1,a2=halves(np.column_stack([a,c]));b1,b2=halves(np.column_stack([b,d]))
    u=a1-b1;v=a2-b2
    split=np.where(u*v>0,np.minimum(abs(u),abs(v)),0.).mean(0)
    ln=np.log2(X);sd=ln.std(0);ln=(ln-ln.mean(0))/sd
    cov=ln.T@ln/X.shape[0]
    delta=a.mean(0)-b.mean(0)
    standardized=delta/sd
    resid=delta.copy()
    for i,row in enumerate(B):
        js=np.flatnonzero(row)
        if len(js):
            coef=np.linalg.solve(cov[np.ix_(js,js)]+.1*np.eye(len(js)),cov[js,i])
            resid[i]-=sd[i]*(coef@standardized[js])
    def budget(y):
        return y+.1*np.sum(B*np.maximum(y[None,:]-y[:,None],0.),axis=0)
    incoming=B/np.maximum(1,B.sum(1))[:,None]
    values=np.column_stack([split[:N],split[N:],np.sqrt(np.maximum(g*g-se2,0)),np.sqrt(np.maximum(raw*raw-se2r,0)),
        np.maximum(g-np.sqrt(se2),0),abs(resid),np.maximum(g-incoming@g,0),budget(g),budget(base[:,1]),budget(raw),
        g/np.sqrt(incoming@(g*g)+np.median(g)**2),raw/d.mean(0),raw/d.std(0,ddof=1),
        np.hypot(g,a.std(0,ddof=1)-b.std(0,ddof=1)),g*np.sqrt(n*se2r/2)])
    # Stop for inspection if the prespecified fallback would be needed.
    if not (values.sum(0)>0).all():raise ArithmeticError('all-zero prior')
    return values
def inputs(x,z,seed,X,B):
    f=prior(x,z,seed)
    c=custom(x,z,seed,X,B,f)
    mult=np.exp2(np.random.default_rng([39101,seed]).normal(size=N))
    F=np.column_stack([f,c,c[:,[CUSTOM.index(s) for s in SCALE[1:]]]*mult[:,None]])
    # Recompute the graph budget AFTER changing feature units.
    scaled=f[:,14]*mult
    F[:,ALL.index('budget_raw_rescaled')]=scaled+.1*np.sum(B*np.maximum(scaled[None,:]-scaled[:,None],0.),axis=0)
    if seed%500==0:
        xm=x*mult[None,:]
        xm0=prior(xm,z,seed)
        cm=custom(xm,z,seed,X*mult[None,:],B,xm0)
        for nm,old,new in zip(CUSTOM,c.T,cm.T):
            np.testing.assert_allclose(F[:,ALL.index(nm+'_rescaled')] if nm in SCALE else old,new,rtol=1.e-8,atol=1.e-10)
    return F
_CACHE=None
def one_joint(arg):
    global _CACHE
    seed,mode=arg
    linear=mode=='linear'; nested=mode=='size'
    w,b,pulse,reporters,eligible,X,panels=observation(seed,linear,nested)
    if mode=='screen':
        # Previously inferred graph only, never load the outcomes here.
        if _CACHE is None:
            with np.load(BASE/'screen.npz') as data:_CACHE=data['arcs']
        B=np.unpackbits(_CACHE[seed-50000],axis=1).astype(bool)
    else:B=infer(X)
    ids=eligible_pool(B,eligible)
    picks=np.array([rank(B,inputs(x,z,seed,X,B),ids,seed%1000==0) for x,z in panels])
    truth=gettruth(w,b,pulse,reporters,eligible,linear)
    return picks,truth,np.isin(np.arange(N),ids),np.packbits(B,axis=-1)
OUT=BASE/'joint'
def choose():
    with np.load(OUT/'screen.npz') as data,np.load(BASE/'screen.npz') as small:
        np.testing.assert_array_equal(data['picks'][:,:,:len(NAMES)],small['picks'])
        for nm in ['truth','seed','pool','arcs']:np.testing.assert_array_equal(data[nm],small[nm])
        counts=data['hits'][:,0].sum(0).astype(int)
    all_inputs=BASE_NAMES+CUSTOM
    s=pd.DataFrame(counts,index=ALL,columns=METHODS).loc[all_inputs].copy()
    s['min_advantage']=s.idop-s[['ppr','undirected']].max(axis=1)
    s['invariant']=~s.index.isin(SCALE)
    s.index.name='input'
    s.sort_values('idop',ascending=False,kind='stable').to_csv(OUT/'screen_counts.csv')
    def top(ids):return list(s.loc[ids].sort_values('idop',ascending=False,kind='stable').index)
    inv=[a for a in all_inputs if a not in SCALE]
    t=top(all_inputs)
    lock={'original_leader':top(BASE_NAMES)[0],'custom_leader':top(CUSTOM)[0],'overall':t[0],'runner_up':t[1],
          'invariant':top(inv)[0],'invariant_alternative':top([a for a in inv if a!='delta_log'])[0],
          'best_standard_invariant':top([a for a in BASE_NAMES if a not in SCALE])[0],
          'best_custom_invariant':top([a for a in CUSTOM if a not in SCALE])[0],
          'relative_only':s.min_advantage.idxmax()}
    print(lock,flush=True)
    file=OUT/'locked.json'
    if file.exists():assert json.loads(file.read_text())==lock
    else:file.write_text(json.dumps(lock,indent=2))
    return lock
if __name__=='__main__':
    init()
    OUT.mkdir(parents=True,exist_ok=True)
    for m in sys.argv[1:]:
        if m!='screen':assert (OUT/'locked.json').exists()
        run(m,ALL,one_joint,workers=9,folder=OUT)
        if m=='screen':choose()

