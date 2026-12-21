"""Recompute the 27 rows in Table S7 from the archived network-level outcomes."""
from pathlib import Path
from argparse import ArgumentParser
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from summarize_grid import summarize

ROOT=Path(__file__).resolve().parent
NAME='Table_S7_robustness.csv'
COLS=['fit_n','score_n','density_mult','noise_mult','density','generated_edges','inferred_edges','slots','idop_rank_total','outside_hits_total','degree_in_pool_total','pagerank_total','ppr_total','symmetric_total','degree_extension_total','expected_random_total','outside_n_total','matched_expected_outside_total','available','n_pool']

def build(path):
    src=pd.read_csv(ROOT/'study_trials.csv.gz')
    t=src.query("series=='replication' and score_n==48")
    assert set(t.seed)==set(range(100,300)) and len(t)==5400
    cells,margins=summarize(t,'replication','fixed')
    s=cells[COLS].sort_values(['fit_n','density_mult','noise_mult'])
    assert len(s)==27 and s.slots.eq(400).all()
    assert (s.idop_rank_total>s.degree_in_pool_total).all()
    assert (s.idop_rank_total>s.pagerank_total).all()
    assert (s.idop_rank_total>s.expected_random_total).all()
    assert (s.outside_hits_total>s.matched_expected_outside_total).all()
    assert (s.outside_hits_total<=s.idop_rank_total).all()
    assert (s.outside_hits_total<=s.outside_n_total).all()
    assert s.idop_rank_total.sum()==2364 and s.outside_hits_total.sum()==2132
    for key,wins,ties in [('ppr_total',20,4),('symmetric_total',14,2),('degree_extension_total',25,0)]:
        assert (s.idop_rank_total>s[key]).sum()==wins
        assert (s.idop_rank_total==s[key]).sum()==ties
    for c in ('vs_degree_in_pool','vs_pagerank','vs_expected_random','outside_gain'):
        assert cells[c+'_grid_lo'].gt(0).all()
    path.mkdir(exist_ok=True,parents=True)
    result=path/NAME
    ref=ROOT.parent/'tables'/NAME
    if result.resolve()==ref.resolve():
        raise ValueError('Choose a separate output directory.')
    s.to_csv(result,index=False,float_format='%.6g')
    pd.testing.assert_frame_equal(pd.read_csv(result),pd.read_csv(ref),check_exact=True)
    print('Table S7 verified. All 27 settings match the distributed table.')

if __name__=='__main__':
    arg=ArgumentParser(description=__doc__)
    arg.add_argument('--out',type=Path,default=Path('regenerated'))
    with threadpool_limits(limits=1):
        build(arg.parse_args().out)
