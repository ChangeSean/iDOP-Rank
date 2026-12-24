from joint import *
class Signed:
    # All random variates are unchanged. Only map the final 10 sign uniforms to a new threshold.
    def __init__(self,seed,prob):
        self.rng=np.random.default_rng(np.random.SeedSequence([71943,seed]).spawn(4)[0])
        self.prob=prob
    def random(self,size):
        draw=self.rng.random(size)
        if size==10:
            return np.where(draw<self.prob,.1,.6)
        return draw
    def __getattr__(self,name):return getattr(self.rng,name)
CHOSEN=['delta_log','cohen_log','delta_raw','budget_raw','sd_scaled','rel_control','control_sd']
STIMS=CHOSEN+['rel_treated','rel_smaller']
def trial(seed):
    result=[]
    for prob in [.2,.5,.8]:
        w,b,pulse,reporters,eligible=system(Signed(seed,prob),1.)
        if prob==.2:
            old=system(np.random.default_rng(np.random.SeedSequence([71943,seed]).spawn(4)[0]),1.)
            for expected,actual in zip(old,(w,b,pulse,reporters,eligible)):assert np.array_equal(expected,actual)
            m=abs(pulse)
        assert np.array_equal(m,abs(pulse))
        a,c=np.random.SeedSequence([9137208,seed]).spawn(2)
        X,_=measured(draw(np.random.default_rng(a),w,b,pulse,120),1.)
        x,z=measured(draw(np.random.default_rng(c),w,b,pulse,48),1.)
        B=infer(X)
        pool=eligible_pool(B,eligible)
        mat=inputs(x,z,seed,X,B)[:,[ALL.index(s) for s in CHOSEN]]
        avg=x[z].mean(0);base=x[~z].mean(0)
        P=np.column_stack([mat,abs(avg-base)/avg,abs(avg-base)/np.minimum(avg,base)])
        picks=rank(B,P,pool)
        truth=gettruth(w,b,pulse,reporters,eligible,False)
        result.append((truth[picks].sum(-1),picks,(pulse<0).sum(),truth[pool].sum()))
    return tuple(np.stack(v) for v in zip(*result))
if __name__=='__main__':
    init()
    start=time.perf_counter()
    seeds=np.arange(140000,141200)
    with ProcessPoolExecutor(max_workers=7,initializer=init) as ex:
        out=[]
        for j,v in enumerate(ex.map(trial,seeds.tolist(),chunksize=4)):
            out.append(v)
            if (j+1)%300==0:print(j+1,time.perf_counter()-start,flush=True)
    H,A,D,T=[np.stack(v) for v in zip(*out)]
    assert H.shape==(1200,3,len(STIMS),4)
    assert np.all(np.diff(D,axis=1)>=0)
    np.savez_compressed(OUT/'stimulus.npz',seed=seeds,names=STIMS,methods=METHODS,hits=H.astype('u1'),picks=A,nneg=D,available=T)
    print(pd.DataFrame(H[:,:,:,0].mean(0).T*100,index=STIMS))
