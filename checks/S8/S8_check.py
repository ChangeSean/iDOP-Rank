"""Check the archived S8 selection, trial aggregates and optional resampling."""
import argparse
from pathlib import Path
import contextlib
import io
import json
import tempfile
import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
RUNS = [
    ('screen',  50000, 5000, ['screen']),
    ('test',   110000, 8000, ['test']),
    ('linear', 120000, 2000, ['linear']),
    ('size',   130000, 1500, ['group12', 'group24', 'group48']),
    ('stimulus',140000,1200, ['negative20', 'negative50', 'negative80'])
]
METHODS = ['idop','ppr','undirected','zero']
UNITS = {'delta_raw','split_raw','denoise_raw','budget_raw','sd_scaled'}
INP = pd.read_csv(DIR/'S8_inputs.csv').set_index('input')
CANDIDATES = list(INP.index)
SCALE_FREE = [x for x in CANDIDATES if x not in UNITS]
LOCK = json.loads((DIR/'S8_locked.json').read_text())
SCREEN = pd.read_csv(DIR/'S8_screen_counts.csv').set_index('input')
SUMMARY = pd.read_csv(DIR/'S8_all_panels.csv').set_index(['panel','input'])
TEST = pd.read_csv(DIR/'S8_independent_test.csv').set_index('input')


def check_selection(counts):
    assert INP.order.tolist() == list(range(1,31))
    assert set(INP.index[~INP.invariant]) == UNITS and len(SCALE_FREE)==25
    s = counts.loc[CANDIDATES].copy()
    s['min_advantage'] = s.idop - s[['ppr','undirected']].max(axis=1)
    s['invariant'] = s.index.isin(SCALE_FREE)
    ordered = s.sort_values('idop',ascending=False,kind='stable')
    pd.testing.assert_frame_equal(ordered,SCREEN)
    top = lambda ids:next(x for x in ordered.index if x in ids)
    standard,extension = CANDIDATES[:15],CANDIDATES[15:]
    lookup = dict(original_leader=top(standard), custom_leader=top(extension),
        overall=ordered.index[0], runner_up=ordered.index[1],
        invariant=top(SCALE_FREE), invariant_alternative=top(set(SCALE_FREE)-{'delta_log'}),
        best_standard_invariant=top(set(standard)-UNITS),
        best_custom_invariant=top(set(extension)-UNITS),
        relative_only=s.min_advantage.idxmax())
    assert LOCK==lookup and lookup['invariant']=='rel_control'
    assert SCREEN.at[lookup['invariant'],'idop']==2410
    table = pd.read_csv(DIR/'S8_selection.csv').set_index('input')
    assert list(table.index)==list(ordered.index)
    assert list(table.index[table.selected])==[lookup['invariant']]
    assert list(table.screen_rank)==list(range(1,31))
    assert list(table.screen_rank_among_invariant.dropna())==list(range(1,26))
    assert list(table.invariant)==list(ordered.invariant)
    for panel in ('screen','test','linear'):
        ref=SUMMARY.loc[panel].loc[table.index]
        for field,suffix in [('hits','hits'),('idop','per_200'),('vs_delta_log_gain','vs_delta_log')]:
            np.testing.assert_allclose(table[panel+'_'+suffix],ref[field])
        if panel=='test':
            for k in ('vs_delta_log_lo','vs_delta_log_hi','holm_vs_delta_log'):
                np.testing.assert_allclose(table['test_'+k],ref[k],equal_nan=True)
    print('Screen: 25 of 30 invariant. Recovered all nine locked choices using screening counts alone.')
    print('Invariant leader:',lookup['invariant'],' Overall leader:',lookup['overall'])


def check_trials():
    total=0
    for name,start,n,labels in RUNS:
        with np.load(DIR/f'S8_{name}.npz', allow_pickle=False) as z:
            names=list(z['names'])
            assert list(z['methods'])==METHODS
            np.testing.assert_array_equal(z['seed'],np.arange(start,start+n))
            p=z['picks'];h=z['hits'].astype('int64')
            assert p.shape==(n,len(labels),len(names),4,2)
            assert (p[...,0]!=p[...,1]).all() and p.max()<80
            assert h.shape==p.shape[:-1] and h.min()>=0 and h.max()<=2
            if name!='stimulus':
                assert [s for s in names if s in CANDIDATES]==CANDIDATES
                ix=np.arange(n)[:,None,None,None,None]
                assert z['pool'][ix,p].all()
                np.testing.assert_array_equal(z['truth'][ix,p].sum(-1),h)
                assert z['arcs'].shape==(n,80,10)
            else:
                assert (np.diff(z['nneg'],axis=1)>=0).all()
                assert (h<=z['available'][:,:,None,None]).all()
            for j,label in enumerate(labels):
                frame=SUMMARY.loc[label].loc[names]
                y=h[:,j]; f=y[:,:,0]; comp=f[:,0:1]
                assert (frame.networks==n).all()
                np.testing.assert_array_equal(f.sum(0),frame.hits)
                np.testing.assert_allclose(y.mean(0)*100,frame[METHODS],rtol=1e-7,atol=1e-12)
                np.testing.assert_array_equal((f>comp).sum(0),frame.wins)
                np.testing.assert_array_equal((f==comp).sum(0),frame.ties)
                np.testing.assert_array_equal((f<comp).sum(0),frame.losses)
                np.testing.assert_allclose((f-comp).mean(0)*100,frame.vs_delta_log_gain,rtol=1e-7,atol=1e-12)
                assert not frame.loc[frame.unit_stress,'scale_invariant'].any()
                if name!='stimulus':
                    assert list(frame.loc[CANDIDATES].index[frame.loc[CANDIDATES].scale_invariant])==SCALE_FREE
                total+=len(frame)
                if label=='screen':
                    check_selection(pd.DataFrame(y.sum(0),index=pd.Index(names,name='input'),columns=METHODS))
                if label=='test':
                    pd.testing.assert_frame_equal(frame.loc[TEST.index], TEST.drop(columns='panel'))
                    assert len(TEST)==30 and TEST.at[LOCK['invariant'],'hits']==3966
                    assert TEST.loc[SCALE_FREE].hits.idxmax()==LOCK['invariant']
                print(f'{label}: {n:,} paired networks, {len(frame)} input vectors, counts and rates matched.')
    assert total==len(SUMMARY)==237
    assert abs(SUMMARY.at[('linear','rel_control'),'vs_delta_log_gain']+3.15)<1e-8


def check_stats():
    import assess
    assess.init()
    with tempfile.TemporaryDirectory() as tmp:
        assess.OUT=Path(tmp)
        (assess.OUT/'locked.json').write_text(json.dumps(LOCK))
        with contextlib.redirect_stdout(io.StringIO()):
            assess.analyze([(name,labels) for name,_,_,labels in RUNS],archive=DIR)
        for file in ('independent_test.csv','all_panels.csv','contrasts.csv','test_blocks.csv'):
            original=pd.read_csv(DIR/('S8_'+file))
            replay=pd.read_csv(assess.OUT/file)
            pd.testing.assert_frame_equal(original,replay,rtol=1e-7,atol=1e-12)
    print('Reproduced all paired contrasts, bootstrap limits, sign tests, Holm corrections and blocks.')


def check_inputs():
    import joint as j
    j.init()
    assert j.BASE_NAMES+j.CUSTOM==CANDIDATES and set(j.SCALE)==UNITS
    for name,start,_,labels in RUNS[:-1]:
        with np.load(DIR/f'S8_{name}.npz',allow_pickle=False) as data:
            assert j.ALL==list(data['names'])
            w,b,pulse,rep,can,X,panels=j.observation(start,name=='linear',name=='size')
            B=j.infer(X)
            np.testing.assert_array_equal(np.packbits(B,axis=1),data['arcs'][0])
            np.testing.assert_array_equal(j.gettruth(w,b,pulse,rep,can,name=='linear'),data['truth'][0])
            idx=j.eligible_pool(B,can)
            for i,(x,z) in enumerate(panels):
                scores=j.inputs(x,z,start,X,B)
                np.testing.assert_array_equal(j.rank(B,scores,idx,True),data['picks'][0,i])
                mult=np.exp2(np.random.default_rng([39101,start]).normal(size=j.N))
                scaled=j.inputs(x*mult,z,start,X*mult,B)
                for f in CANDIDATES:
                    v=scaled[:,j.ALL.index(f)]
                    ref=f if f not in UNITS else 'raw_rescaled' if f=='delta_raw' else f+'_rescaled'
                    np.testing.assert_allclose(v,scores[:,j.ALL.index(ref)],rtol=1e-8,atol=1e-10)
                    if f in UNITS:
                        assert not np.allclose(v,scores[:,j.ALL.index(f)])
    print('First-network checks in the four main files reproduced fitted graphs, labels, nominations and rescaling for all 30 inputs.')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without the -O flag to enable all checks.')
    ap=argparse.ArgumentParser()
    ap.add_argument('--stats',action='store_true',help='Rebuild the paired bootstrap and test summaries.')
    ap.add_argument('--inputs',action='store_true',help='Regenerate selected networks and change feature units.')
    a=ap.parse_args()
    check_trials()
    if a.inputs:check_inputs()
    if a.stats:check_stats()
    print('S8 checks passed.')

