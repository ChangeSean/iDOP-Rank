"""Check S1 node identities against the same seeds and relative input in S8.

Run from the supplementary S1 folder with its sibling S8 available.
python -B check_transfer.py
python -B check_transfer.py --s8 PATH_TO_S8 --write
Use --write only to regenerate the three S1_transfer*.csv files.
Requires Python, numpy and pandas. No network access is used.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent

def split(x):
    return set(str(x).split('|')) if x else set()

def run(args):
    old=pd.read_csv(args.s1/'S1_networks.csv',keep_default_na=False)
    with np.load(args.s8/'S8_test.npz',allow_pickle=False) as z:
        assert np.array_equal(z['seed'],old.seed.to_numpy())
        labels=list(z['methods'])
        idx=list(z['names']).index('rel_control')
        picks=z['picks'][:,0,idx]
        truth=z['truth']
        hits=z['hits'][:,0,idx]
    assert len(old)==8000
    j0,j1=labels.index('zero'),labels.index('idop')
    rows=[]
    for row,p,mask,t in zip(old.itertuples(),picks,truth,hits):
        keys=lambda v:[f'g{i:03}' for i in v]
        yes=set(keys(np.flatnonzero(mask)))
        assert yes==split(row.true_low_nodes)
        assert '|'.join(keys(p[j1]))==row.inferred_idop_rank_picks
        outranked=split(row.inferred_outside_both)
        pool=split(row.pool)
        assert outranked.issubset(pool)
        all_hits=split(row.top_eight_effects)
        assert yes.issubset(all_hits)
        before=keys(p[j0])
        after=keys(p[j1])
        assert all(len(set(ls))==2 and set(ls).issubset(pool) for ls in (before,after))
        assert len(yes.intersection(before))==t[j0]
        assert len(yes.intersection(after))==t[j1]==row.inferred_idop_rank_hits
        for node in sorted(set(before)|set(after)):
            b,a=node in before,node in after
            status='retained' if b and a else ('added' if a else 'lost')
            rows.append([row.seed,row.block,node,before.index(node)+1 if b else 0,
                     after.index(node)+1 if a else 0,status,int(node in yes),int(node in all_hits),
                     int(node in outranked)])
    pairs=pd.DataFrame(rows,columns='seed block node input_slot idop_slot status true_low_hit top_eight_hit outside_both'.split())
    assert not pairs.duplicated(['seed','node']).any()
    groups={'initial':pairs.input_slot>0,'final':pairs.idop_slot>0}
    for key in ('retained','added','lost'):
        groups[key]=pairs.status==key
    summary=[]
    for key,mask in groups.items():
        r=pairs[mask]
        low=r.true_low_hit.sum()
        other=r.top_eight_hit.sum()-low
        summary.append([key,len(r),low,other,len(r)-low-other,r.outside_both.sum(),
                        (r.true_low_hit*r.outside_both).sum()])
    sm=pd.DataFrame(summary,columns='status nominations true_low_hits other_hits misses outside_both_nominations outside_both_hits'.split())
    smi=sm.set_index('status')
    assert smi.loc['initial','nominations']==smi.loc['final','nominations']==16000
    for tag,m in [('added','final'),('lost','initial')]:
        assert (smi.loc['retained']+smi.loc[tag]).equals(smi.loc[m])
    block=pairs.groupby('block')[['seed']].nunique().rename(columns={'seed':'networks'})
    assert len(block)==80 and block.networks.eq(100).all()
    for key,mask in groups.items():
        r=pairs[mask]
        block[key]=r.groupby('block').true_low_hit.sum()
        block[key+'_outside']=(r.true_low_hit*r.outside_both).groupby(r.block).sum()
    block=block.fillna(0).astype(int).reset_index()
    ref=pd.read_csv(args.s1/'S1_blocks.csv')
    assert np.array_equal(block.final.to_numpy(),ref.inferred_idop_rank_hits.to_numpy())
    for name,table in [('pairs',pairs),('summary',sm),('blocks',block)]:
        path=here/('S1_transfer_'+name+'.csv')
        if args.write:table.to_csv(path,index=False)
        pd.testing.assert_frame_equal(pd.read_csv(path),table.reset_index(drop=True),check_dtype=False)
    print(sm.to_string(index=False))
    print('S1 transfer counts verified against S8, including the topology exclusions.')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--s1',type=Path,default=here)
    parser.add_argument('--s8',type=Path,default=here.parent/'S8')
    parser.add_argument('--write',action='store_true')
    run(parser.parse_args())

