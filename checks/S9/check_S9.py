"""Validate every S9 hit and all plotted estimates independently of the simulation modules."""
from pathlib import Path
import json
import os
for k in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent
KEY = ['structure', 'reporters', 'regime']
SCREEN = {(s, 'terminal' if s == 'narrow' else 'any', g)
          for s in ['modular', 'fan_in', 'fan_out', 'narrow'] for g in ['supplied', 'inferred']}
FROZEN = {('narrow', 'terminal', 'supplied'), ('modular', 'any', 'inferred')}
PRIMARY = ['idop_rank', 'ppr', 'symmetric']
ALL = PRIMARY + ['input']
MODES = ['sup_sup', 'inf_inf']
PERCENT = [25, 50, 75, 100]


def read(name):
    if name.endswith('_trials'):
        return pd.read_csv(P/f'S9_{name}.csv.gz', keep_default_na=False, dtype={'targets': str})
    return pd.read_csv(P/f'S9_{name}.csv')


def ids(x):
    return set(map(int, x.split('|'))) if x else set()


def recount(frame, methods):
    labels = [ids(x) for x in frame.targets]
    assert all(len(t) <= 8 and t <= set(range(80)) for t in labels)
    for m in methods:
        picks = [ids(v) for v in frame[m+'_ids']]
        assert all(len(v) == 2 and v <= set(range(80)) for v in picks)
        np.testing.assert_array_equal(frame[m], [len(v & t) for v, t in zip(picks, labels)])


def bootstrap(D, seed):
    n = len(D)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(100):
        indices = rng.integers(n, size=(100, n))
        counts = np.array([np.bincount(r, minlength=n) for r in indices], dtype=float)
        out.append((counts @ D)*100/n)
    return np.quantile(np.vstack(out), [.00625, .025, .975, .99375], axis=0)


def eq(x, y):
    np.testing.assert_allclose(np.asarray(x, float), np.asarray(y, float), rtol=1e-8, atol=1e-8)


def check_stage(name, start, n, cells, methods):
    t = read(name+'_trials')
    summary = read(name).set_index(KEY)
    assert set(summary.index) == cells and summary.index.is_unique
    assert len(t) == len(cells)*n and not t.duplicated(KEY+['seed']).any()
    assert set(t.groupby(KEY).groups) == cells
    assert set(t) == set(KEY+['targets', 'seed'] + [c for k in methods for c in (k, k+'_ids')])
    assert (t.groupby(['structure', 'reporters', 'seed']).targets.nunique() == 1).all()
    recount(t, methods)
    for ix, q in t.groupby(KEY):
        np.testing.assert_array_equal(q.seed, np.arange(start, start+n))
        s = summary.loc[ix]
        assert s.networks == n
        eq(s[methods], q[methods].mean()*100)
        D = q.idop_rank.to_numpy()[:, None]-q[methods[1:]].values
        eq(s[['vs_'+k for k in methods[1:]]], D.mean(0)*100)
        if name == 'screen':
            eq(s['minimum'], np.min(D.mean(0))*100)
        else:
            ci = bootstrap(D, 41910)
            for j, m in enumerate(methods[1:]):
                prefix = 'input_' if m == 'input' else m+'_family_'
                use = [1, 2] if m == 'input' else [0, 3]
                eq(s[[prefix+'lo', prefix+'hi']], ci[use, j])
    print(f'{name}: {len(t)} records across {len(cells)} setting/source pairs verified.')


def check_confirmation():
    t = read('confirmation_trials')
    np.testing.assert_array_equal(t.seed, np.arange(220000, 228000))
    summary = read('confirmation').set_index('method')
    results = read('confirmation_contrasts').set_index('contrast')
    cols = [g+'_'+m for g in MODES for m in ALL] + [f'recip_{pc}' for pc in PERCENT]
    assert set(summary.index) == set(cols) and summary.index.is_unique
    assert set(t) == set(['seed', 'targets'] + [x for k in cols for x in (k, k+'_ids')])
    recount(t, cols)
    eq(summary.loc[cols, 'hits'], t[cols].sum())
    eq(summary.loc[cols, 'per_200'], t[cols].mean()*100)
    assert all(ids(x) == ids(y) for x, y in zip(t.recip_100_ids, t.sup_sup_symmetric_ids))
    diffs = {g+'_vs_'+m: t[g+'_idop_rank']-t[g+'_'+m] for g in MODES for m in ALL[1:]}
    for pc in PERCENT:
        diffs[f'recip_{pc}_vs_symmetric'] = t[f'recip_{pc}']-t.sup_sup_symmetric
    assert set(results.index) == set(diffs) and results.index.is_unique
    D = np.column_stack(list(diffs.values()))
    eq(results.loc[list(diffs), 'difference'], D.mean(0)*100)
    ci = bootstrap(D, 967021)
    for j, k in enumerate(diffs):
        family = k in {s+'_vs_'+m for s in MODES for m in ('ppr', 'symmetric')}
        point = k.endswith('_input') or k.startswith('recip_') or k == 'sup_sup_vs_symmetric'
        row = results.loc[k]
        for relevant, fields, q in [(family, ['family_lo', 'family_hi'], [0, 3]),
                                    (point, ['lo', 'hi'], [1, 2])]:
            if relevant:
                eq(row[fields], ci[q, j])
            else:
                assert row[fields].isna().all()
    print('Confirmation and arrow series: 8000 matched networks verified.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled.')
    selected = json.loads((P/'S9_selected.json').read_text(encoding='utf8'))
    assert {tuple(r[x] for x in KEY) for r in selected} == FROZEN and len(selected) == 2
    check_stage('screen', 200000, 240, SCREEN, PRIMARY)
    check_stage('repeat', 210000, 2000, FROZEN, ALL)
    check_confirmation()
    print('S9 verified. All retained counts, gains and bootstrap intervals agree.')
