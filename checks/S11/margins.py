"""Verify the single-edge retention bound and the uniform-choice comparison.
Run after check_S11.py. Pass --write to regenerate S11_margins.csv.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
T=P.parent if (P.parent/'S2-S6').exists() else P.parent/'Tables'
def run(write=False):
    n=pd.read_csv(T/'S2-S6/S2_nodes.csv',float_precision='round_trip')
    f=pd.read_csv(P/'S11_edges.csv',float_precision='round_trip')
    a=pd.read_csv(P/'S11_entrants.csv',float_precision='round_trip')
    cols=['study','context','gene']
    uni=[]
    for (study,ctx),rows in f.groupby(cols[:2],sort=False):
        full=n[(n.study==study)&(n.context==ctx)]
        k=int(rows.quota.iloc[0])
        cutoff=full.loc[full.idop_rank_position.eq(k+1),'idop_score'].item()
        q=rows[cols+['symbol','source','source_symbol','flow','score','rank','quota','score_drop','deleted_rank','out','flow_rank']].copy()
        q['first_excluded']=cutoff
        q['baseline_margin']=q.score-cutoff
        q['twice_transfer']=2*q.flow
        q['tolerance']=1.e-8*max(1.,full.p_relative.max())
        q['certified_retained']=q.baseline_margin>q.twice_transfer+q.tolerance
        assert (q.baseline_margin>=-q.tolerance).all()
        assert not (q.certified_retained&q.out).any()
        assert ((q.score_drop>0)&(q.score_drop<q.flow)).all()
        uni.append(q)
    q=pd.concat(uni,ignore_index=True)
    file=P/'S11_margins.csv'
    if write:q.to_csv(file,index=False,lineterminator='\n')
    pd.testing.assert_frame_equal(q,pd.read_csv(file),check_dtype=False,rtol=1.e-9,atol=1.e-12)
    m=a[a.n_positive.ge(2)].set_index(cols).sort_index()
    g=f.groupby(cols)
    assert (g.is_max_drop.sum()==1).all()
    assert (f.loc[f.flow_rank==1,'is_max_drop']).all()
    assert (g.flow.apply(lambda v:(v==v.max()).sum())==1).all()
    assert (a.any_single_out==a.top_out).all()
    assert not (a.any_single_out&~a.all_out).any()
    assert (g.out.mean().reindex(m.index).round(10)==(m.n_single_out/m.n_positive).round(10)).all()
    print('Certified',q.certified_retained.sum(),'/',len(q),'actual exits',q.out.sum())
    print('At least two incoming transfers:',len(m),'strongest exits',m.top_out.sum(),
          'uniform expected exits',(m.n_single_out/m.n_positive).sum(),
          'expected agreement on largest drop under uniform selection',(1/m.n_positive).mean())
    print('Max absolute balance error',pd.read_csv(P/'S11_checks.csv').max_balance_error.max())
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    run(parser.parse_args().write)
