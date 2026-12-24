from joint import *
from scipy.stats import binom
def sign_flip(d):
    # Reassign signs to absolute differences of 1 and 2, preserve ties.
    a,b=int((abs(d)==1).sum()),int((abs(d)==2).sum())
    amount=abs(int(d.sum()))
    if amount==0:return 1.
    k=np.arange(2*b+1)
    mass=np.convolve(binom.pmf(np.arange(a+1),a,.5),np.where(k%2==0,binom.pmf(k//2,b,.5),0.))
    return min(1.,float(mass[abs(2*np.arange(len(mass))-a-2*b)>=amount].sum()))
def holm(v):
    p=np.argsort(v)
    ans=np.ones(len(v))
    ans[p]=np.minimum(1,np.maximum.accumulate(v[p]*np.arange(len(v),0,-1)))
    return ans
def intervals(arr,seed):
    rng=np.random.default_rng(seed)
    n=len(arr)
    pieces=[]
    for _ in range(50):
        w=np.stack([np.bincount(row,minlength=n) for row in rng.integers(n,size=(100,n))])
        pieces.append(w.astype(float)@arr*(100/n))
    lo,hi=np.quantile(np.vstack(pieces),[.025,.975],axis=0)
    return lo,hi
def analyze(params, archive=None):
    allrows=[];details=[];blocks=[]
    lock=json.loads((OUT/'locked.json').read_text())
    for idrun,(name,conditions) in enumerate(params):
        dat=np.load(OUT/(name+'.npz') if archive is None else archive/('S8_'+name+'.npz'))
        names=list(dat['names'])
        h=dat['hits'].astype(int)
        assert len(conditions)==h.shape[1]
        if 'truth' in dat.files:
            ix=np.arange(len(h))[:,None,None,None,None]
            assert np.all(dat['pool'][ix,dat['picks']])
            assert np.array_equal(dat['truth'][ix,dat['picks']].sum(-1),h)
        for j,label in enumerate(conditions):
            y=h[:,j]
            n=len(h)
            print(label,n,flush=True)
            row={a:dict(panel=label,input=a,networks=n,hits=y[:,i,0].sum(),**{k:y[:,i,jj].mean()*100 for jj,k in enumerate(METHODS)}) for i,a in enumerate(names)}
            contrasts={}
            base=y[:,0,:]
            for i,nm in enumerate(names):
                f=y[:,i,0]
                p=dat['picks'][:,j,i,0,:]
                old=dat['picks'][:,j,0,0,:]
                row[nm]['share_picks']=((p[:,:,None]==old[:,None,:]).any(-1)).mean()
                row[nm]['wins']=sum(f>base[:,0]);row[nm]['losses']=sum(f<base[:,0])
                row[nm]['ties']=sum(f==base[:,0])
                contrasts[nm,'vs_delta_log']=f-base[:,0]
                for k in range(1,4):
                    contrasts[nm,METHODS[k]]=f-y[:,i,k]
                    contrasts[nm,'interaction_'+METHODS[k]]=f-base[:,0]-(y[:,i,k]-base[:,k])
                for ref in [lock['overall'],lock['runner_up'],lock['invariant'],lock['original_leader'],'control_sd']:
                    if ref in names:
                        contrasts[nm,'vs_'+ref]=f-y[:,names.index(ref),0]
                variant='raw_rescaled' if nm=='delta_raw' else nm+'_rescaled'
                if variant in names:
                    contrasts[nm,'change_units']=y[:,names.index(variant),0]-f
                if name=='test':
                    for k,whom in [(0,'vs_delta_log'),(1,'ppr'),(2,'undirected'),(3,'zero')]:
                        cmp=y[:,i,k] if k!=0 else base[:,0]
                        delta=(f-cmp).reshape(-1,100).sum(1)
                        blocks.append(dict(input=nm,comparator=whom,win=(delta>0).sum(),tie=(delta==0).sum(),loss=(delta<0).sum()))
            lo,hi=intervals(np.column_stack(list(contrasts.values())),791101+idrun)
            for k,((nm,comp),d) in enumerate(contrasts.items()):
                m=100*d.mean()
                r=dict(panel=label,input=nm,comparison=comp,gain=m,lo=lo[k],hi=hi[k])
                if comp in ['vs_delta_log','ppr','undirected','zero','vs_budget_raw','vs_delta_raw','vs_rel_control']:
                    r['p']=sign_flip(d)
                details.append(r)
                if comp in ['vs_delta_log','ppr','undirected','zero']:
                    row[nm][comp+'_gain']=m;row[nm][comp+'_lo']=lo[k];row[nm][comp+'_hi']=hi[k]
            allrows+=list(row.values())
    rows=pd.DataFrame(allrows)
    detail=pd.DataFrame(details)
    for label,frame in detail.groupby('panel'):
        for test in ['vs_delta_log','ppr','undirected','zero']:
            ids=frame.index[(frame.comparison==test)&(frame.input.isin(BASE_NAMES+CUSTOM))&((frame.input!='delta_log')|(test!='vs_delta_log'))]
            corrected=holm(frame.loc[ids,'p'].to_numpy())
            detail.loc[ids,'holm']=corrected
            if test=='vs_delta_log':
                dct=dict(zip(frame.loc[ids,'input'],corrected))
                mask=rows.panel==label
                rows.loc[mask,'holm_vs_delta_log']=rows.loc[mask,'input'].map(dct)
    rows['scale_invariant']=~rows.input.isin(SCALE+['raw_rescaled']+[n+'_rescaled' for n in SCALE])
    rows['unit_stress']=rows.input.str.endswith('_rescaled')
    rows['source']=np.where(rows.input.isin(BASE_NAMES),'standard',np.where(rows.input.isin(CUSTOM),'extension','diagnostic'))
    rows.to_csv(OUT/'all_panels.csv',index=False,float_format='%.8g')
    detail.to_csv(OUT/'contrasts.csv',index=False,float_format='%.8g')
    pd.DataFrame(blocks).to_csv(OUT/'test_blocks.csv',index=False)
    primary=rows.query("panel=='test' and not unit_stress").sort_values('idop',ascending=False)
    primary.to_csv(OUT/'independent_test.csv',index=False,float_format='%.8g')
    print(primary[['input','hits','idop','ppr','undirected','zero','vs_delta_log_gain','vs_delta_log_lo','vs_delta_log_hi','holm_vs_delta_log']].head(10).round(3).to_string(index=False))
if __name__=='__main__':
    init()
    pairs=[('screen',['screen']),('test',['test']),('linear',['linear']),('size',['group12','group24','group48']),('stimulus',['negative20','negative50','negative80'])]
    analyze([(nm,lab) for nm,lab in pairs if (OUT/(nm+'.npz')).exists()])
