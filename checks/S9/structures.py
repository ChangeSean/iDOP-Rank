"""Reproduce the four displayed settings and the independent repeat in Table S9."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import time

from generator import np, draw, measured, knockout_truth, infer, degree, HASH
import pandas as pd
from scipy.sparse import csr_matrix
from ranking import scores
from initial_score import initial_score
from experiment import init, eligible_pool

P = Path(__file__).resolve().parent
# Use the generator's original stream IDs, independent of display order.
STREAM = {'modular': 2, 'fan_in': 4, 'fan_out': 3, 'narrow': 7}
PLACEMENT = {s: ('terminal' if s == 'narrow' else 'any') for s in STREAM}
KEY = ['structure', 'reporters', 'regime']
PRIMARY = ['idop_rank', 'ppr', 'symmetric']
REPEAT = PRIMARY + ['input']


def model(seed, s, placement):
    if s not in STREAM or placement != PLACEMENT[s]:
        raise ValueError("Unsupported structure or reporter placement")
    ss = np.random.SeedSequence([114143, seed, STREAM[s]])
    rng, e, f, c = map(np.random.default_rng, ss.spawn(4))
    labels = rng.permutation(80)
    a = np.zeros((80, 80), bool)
    weights = np.ones_like(a, dtype=float)
    if s == 'narrow':
        # Tree is the display label for the converging four-layer network.
        lev = np.repeat(np.arange(4), [30, 22, 16, 12])[labels]
        weights = (lev[:, None] == lev[None, :] + 1).astype(float)
        for j in range(1, 4):
            ii = np.flatnonzero(lev == j)
            a[ii, rng.choice(np.flatnonzero(lev == j-1), len(ii))] = True
    else:
        a[labels, np.roll(labels, 1)] = True
        if s == 'modular':
            cl = rng.permutation(np.repeat(np.arange(4), 20))
            weights[cl[:, None] == cl[None, :]] = 5
        elif s == 'fan_in':
            weights[labels[:8], :] = 10
        elif s == 'fan_out':
            weights[:, labels[:8]] = 10
    weights[a] = 0
    np.fill_diagonal(weights, 0)
    ids = rng.choice(a.size, 240-int(a.sum()), replace=False, p=weights.ravel()/weights.sum())
    a.ravel()[ids] = True
    assert a.sum() == 240 and not a.diagonal().any()
    w = a*rng.uniform(.35, 1.2, a.shape)*np.where(rng.random(a.shape) < .3, -1., 1.)
    w *= 2.8/np.maximum(1e-20, abs(w).sum(1, keepdims=True))
    bias = e.normal(-.65, .45, 80)
    rep = np.sort(e.choice(np.flatnonzero(lev == 3) if placement == 'terminal' else 80, 8, replace=False))
    can = ~np.isin(np.arange(80), rep)
    pulse = np.zeros(80)
    pulse[e.choice(np.flatnonzero(can), 10, replace=False)] = e.uniform(1.3, 2.3, 10)*np.where(e.random(10) < .2, -1., 1.)
    X, _ = measured(draw(f, w, bias, pulse, 120), 1.)
    Y, g = measured(draw(c, w, bias, pulse, 48), 1.)
    return w, bias, pulse, rep, can, X, initial_score(Y, g)


def choose(r, pool):
    return pool[np.lexsort((HASH[pool], -r[pool]))[:2]]


def targets(w, b, pulse, reporters, eligible):
    effect = knockout_truth(w, b, pulse, reporters)
    order = np.argsort(-np.where(eligible, effect, -1), kind='stable')[:8]
    d = degree(w != 0)
    hits = np.zeros(80, bool)
    hits[order] = (d[order] <= np.median(d)) & (effect[order] > 0)
    return hits


def outcomes(hit, picks):
    record = {'targets': '|'.join(map(str, np.flatnonzero(hit)))}
    for k, idx in picks.items():
        record[k] = int(hit[idx].sum())
        record[k+'_ids'] = '|'.join(map(str, idx))
    return record


def trial(args):
    # Screen both graph sources. In the repeat, evaluate the frozen source only.
    seed, s, placement, selected_source = args
    w, b, pulse, rep, can, X, p = model(seed, s, placement)
    graphs = {}
    if selected_source in (None, 'supplied'):
        graphs['supplied'] = w != 0
    if selected_source in (None, 'inferred'):
        graphs['inferred'] = infer(X)
    picks = {}
    for regime, graph in graphs.items():
        pool = eligible_pool(graph, can)
        r = scores(csr_matrix(graph.astype(float)), p)[0]
        if selected_source is not None:
            r['input'] = p
        picks[regime] = {k: choose(value, pool) for k, value in r.items()}
    hit = targets(w, b, pulse, rep, can)
    return [dict(seed=seed, structure=s, reporters=placement, regime=regime, **outcomes(hit, pos))
            for regime, pos in picks.items()]


def run(cells, lo, n, name):
    start = time.perf_counter()
    jobs = [(seed, *cell) for cell in cells for seed in range(lo, lo+n)]
    rows = []
    with ProcessPoolExecutor(max_workers=7, initializer=init) as ex:
        for i, records in enumerate(ex.map(trial, jobs, chunksize=8), 1):
            rows.extend(records)
            if i % 500 == 0:
                print(name, i, round(time.perf_counter()-start, 1), flush=True)
    frame = pd.DataFrame(rows)
    assert not frame.duplicated(KEY + ['seed']).any()
    assert len(frame) == len(jobs)*(2 if name == 'screen' else 1)
    frame.to_csv(P/f'S9_{name}_trials.csv.gz', index=False)
    return frame


def summary(frame, name):
    results = []
    methods = PRIMARY if name == 'screen' else REPEAT
    for ix, q in frame.groupby(KEY):
        row = dict(zip(KEY, ix))
        n = len(q)
        row['networks'] = n
        for k in methods:
            row[k] = q[k].mean()*100
        for k in methods[1:]:
            row['vs_'+k] = row['idop_rank'] - row[k]
        if name == 'screen':
            row['minimum'] = min(row['vs_ppr'], row['vs_symmetric'])
        else:
            rng = np.random.default_rng(41910)
            diff = q.idop_rank.to_numpy()[:, None] - q[methods[1:]].to_numpy()
            y = np.concatenate([diff[rng.integers(n, size=(250, n))].mean(1)
                                for _ in range(40)])*100
            for j, m in enumerate(methods[1:]):
                probs = [.025, .975] if m == 'input' else [.00625, .99375]
                prefix = 'input_' if m == 'input' else m+'_family_'
                row[prefix+'lo'], row[prefix+'hi'] = np.quantile(y[:, j], probs)
        results.append(row)
    return pd.DataFrame(results)


if __name__ == '__main__':
    init()
    # The original full screen fixed these two settings. Do not reselect on this subset.
    selected = json.loads((P/'S9_selected.json').read_text(encoding='utf8'))
    stages = [('screen', [(s, g, None) for s, g in PLACEMENT.items()], 200000, 240),
              ('repeat', [tuple(x[k] for k in KEY) for x in selected], 210000, 2000)]
    for name, cells, first, n in stages:
        result = summary(run(cells, first, n, name), name)
        result.to_csv(P/f'S9_{name}.csv', index=False, float_format='%.9g')
        print(result.to_string(index=False), flush=True)
