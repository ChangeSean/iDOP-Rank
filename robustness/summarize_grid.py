"""Summarize fixed-budget endpoints, pairing entire seed families across settings."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

BASE=Path(__file__).resolve().parent
KEY=['density_mult','fit_n','noise_mult']
methods=['idop_rank','degree_in_pool','pagerank','ppr','symmetric','degree_extension']
compare=methods[1:]+['expected_random']
basic=methods+['outside_hits','outside_n','joint_missed','expected_random','matched_expected_outside',
               'possible_hits','available','max_recoverable','n_pool','generated_edges','inferred_edges',
               'edge_precision','edge_recall','true_median','inferred_median','density','idop_rank_actual_low',
               'pool_outside','expected_random_outside','ppr_shared','symmetric_shared']
def summarize(data,phase,mode):
    A=data.sort_values(['seed']+KEY)
    levels=A[KEY].drop_duplicates().reset_index(drop=True)
    n=A.seed.nunique()
    assert A.groupby('seed').size().eq(27).all() and not A.duplicated(keycols:=KEY+['seed']).any()
    assert len(levels)==27
    M={c:A[c].to_numpy().reshape(n,27) for c in basic}
    for m in compare:
        M['vs_'+m]=M['idop_rank']-M[m]
    M['outside_gain']=M['outside_hits']-M['matched_expected_outside']
    M['ppr_unique_f']=M['idop_rank']-M['ppr_shared']
    M['ppr_unique_other']=M['ppr']-M['ppr_shared']
    M['symmetric_unique_f']=M['idop_rank']-M['symmetric_shared']
    M['symmetric_unique_other']=M['symmetric']-M['symmetric_shared']
    rng=np.random.default_rng(96483)
    draws=rng.integers(n,size=(5000,n))
    W=np.stack([np.bincount(i,minlength=n) for i in draws])/n
    def pointwise(x):
        # Equal weight to every network family in a cell.
        y=W@x
        return np.quantile(y,[.025,.975],axis=0)
    df=levels.copy()
    df['score_n']=48 if mode=='fixed' else (df.fit_n*.4).astype(int)
    df['log2_sigma']=df.noise_mult*.065
    df['series']=phase
    df['panel']=mode
    df['networks']=n
    df['slots']=2*n
    extras={}
    for c,x in M.items():
        df[c]=x.mean(axis=0)
        if c in methods or c in ['outside_hits','joint_missed','outside_n','ppr_shared','symmetric_shared','matched_expected_outside','expected_random']:
            extras[c+'_total']=x.sum(axis=0)
        if c in ['outside_gain','idop_rank','outside_hits'] or c.startswith('vs_'):
            lo,hi=pointwise(x)
            extras[c+'_lo']=lo
            extras[c+'_hi']=hi
            # Family-wise band over all 27 conditions, separately by comparison.
            s=x.std(axis=0,ddof=1)/np.sqrt(n)
            centered=(W@x)-x.mean(axis=0)
            z=np.divide(centered,s,out=np.zeros_like(centered),where=s>0)
            crit=np.quantile(abs(z).max(axis=1),.95)
            extras[c+'_grid_lo']=x.mean(axis=0)-crit*s
            extras[c+'_grid_hi']=x.mean(axis=0)+crit*s
    extras['yield_per_slot']=df.idop_rank/2
    extras['outside_fraction']=df.outside_hits/df.idop_rank
    extras['outside_rate_per_nomination']=df.outside_hits/df.outside_n
    extras['idop_rank_capture_of_available']=df.idop_rank/df.available
    extras['network_with_hit']=(M['idop_rank']>0).mean(0)
    extras['network_with_outside_hit']=(M['outside_hits']>0).mean(0)
    df=pd.concat([df,pd.DataFrame(extras)],axis=1)
    # Average over the other two factors for each seed before resampling.
    marg=[]
    vals=['idop_rank','outside_hits','degree_in_pool','pagerank','ppr','symmetric','expected_random',
          'matched_expected_outside','outside_gain','available','n_pool','density','generated_edges',
          'inferred_edges','vs_ppr','vs_symmetric','vs_degree_in_pool','vs_pagerank','vs_expected_random','degree_extension','vs_degree_extension']
    for dim in ['all']+KEY:
        factors=[0] if dim=='all' else sorted(levels[dim].unique())
        for lev in factors+([] if dim=='all' else ['high_minus_low']):
            row=dict(series=phase,panel=mode,factor=dim,level=lev,networks=n)
            for c in vals:
                if dim=='all': v=M[c].mean(axis=1)
                elif lev=='high_minus_low':
                    v=M[c][:,levels[dim]==factors[-1]].mean(1)-M[c][:,levels[dim]==factors[0]].mean(1)
                else: v=M[c][:,levels[dim]==lev].mean(1)
                row[c]=v.mean()
                row[c+'_lo'],row[c+'_hi']=pointwise(v)
            marg.append(row)
    return df,pd.DataFrame(marg)

def main():
    t=pd.read_csv(BASE/'study_trials.csv.gz')
    assert t.shape[0]==13500 and t.seed.nunique()==300
    summaries=[]; margins=[]
    for phase,original in t.groupby('series'):
        for mode,mask in [('fixed',original.score_n==48),('scaled',original.score_n*5==original.fit_n*2)]:
            a,r=summarize(original[mask],phase,mode)
            summaries.append(a)
            margins.append(r)
    for filename,frames in [('conditions',summaries),('factor_summary',margins)]:
        t=pd.concat(frames,ignore_index=True)
        t.to_csv(BASE/(filename+'.csv'),index=False,float_format='%.10g')
    print('Rebuilt 27 cells × 2 seed sets × 2 analysis panels.')
if __name__=='__main__':
    with threadpool_limits(limits=1): main()
