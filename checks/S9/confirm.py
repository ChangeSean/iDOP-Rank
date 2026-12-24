"""Independent Tree confirmation and the paired-arrow series in Figure 3d,e."""
from concurrent.futures import ProcessPoolExecutor
import time
from structures import (P, np, pd, init, model, infer, eligible_pool, csr_matrix,
                        scores, targets, choose, outcomes, REPEAT)
from ranking import idop_rank

MODES = ['sup_sup', 'inf_inf']
PERCENTAGES = [25, 50, 75, 100]


def evaluate(seed):
    w, b, pulse, rep, can, X, p = model(seed, 'narrow', 'terminal')
    truth = w != 0
    stored = {}
    supplied = eligible_pool(truth, can)
    for mode, graph in zip(MODES, [truth, infer(X)]):
        pool = supplied if mode == 'sup_sup' else eligible_pool(graph, can)
        r = scores(csr_matrix(graph.astype(float)), p)[0]
        r['input'] = p
        for m in REPEAT:
            stored[mode+'_'+m] = choose(r[m], pool)

    # Add reverse arrows for scoring only, using nested sets of original arrows.
    rng = np.random.default_rng([7757, seed])
    t, s = np.where(truth)
    order = rng.permutation(240)
    for pc in PERCENTAGES:
        ix = order[:pc*240//100]
        B = truth.copy()
        B[s[ix], t[ix]] = True
        r = idop_rank(csr_matrix(B.astype(float)), p)[0]
        stored[f'recip_{pc}'] = choose(r, supplied)
    assert set(stored['recip_100']) == set(stored['sup_sup_symmetric'])
    return dict(seed=seed, **outcomes(targets(w, b, pulse, rep, can), stored))


def summarise(q):
    cols = [k+'_'+m for k in MODES for m in REPEAT] + [f'recip_{pc}' for pc in PERCENTAGES]
    vals = q[cols].to_numpy().astype(float)
    data = pd.DataFrame(dict(method=cols, hits=vals.sum(0).astype(int), per_200=vals.mean(0)*100))
    contrasts = {k+'_vs_'+m: q[k+'_idop_rank']-q[k+'_'+m] for k in MODES for m in REPEAT[1:]}
    for pc in PERCENTAGES:
        contrasts[f'recip_{pc}_vs_symmetric'] = q[f'recip_{pc}'] - q['sup_sup_symmetric']
    D = np.column_stack(list(contrasts.values())).astype(float)
    rng = np.random.default_rng(967021)
    n = len(q)
    boot = []
    for _ in range(100):
        W = np.stack([np.bincount(j, minlength=n) for j in rng.integers(n, size=(100, n))])
        boot.append((W@D)*100/n)
    ci = np.quantile(np.vstack(boot), [.00625, .025, .975, .99375], axis=0)
    pairs = pd.DataFrame(dict(contrast=list(contrasts), difference=D.mean(0)*100,
                              family_lo=ci[0], lo=ci[1], hi=ci[2], family_hi=ci[3]))
    # 0% uses the same paired contrast as Tree vs RL on the supplied graph.
    # Retain both intervals there and only the displayed interval elsewhere.
    point = pairs.contrast.str.startswith('recip_') | pairs.contrast.str.endswith('_input')
    pairs.loc[point, ['family_lo', 'family_hi']] = np.nan
    pairs.loc[~point & (pairs.contrast != 'sup_sup_vs_symmetric'), ['lo', 'hi']] = np.nan
    return data, pairs


if __name__ == '__main__':
    init()
    start = time.perf_counter()
    out = []
    with ProcessPoolExecutor(max_workers=8, initializer=init) as ex:
        for i, v in enumerate(ex.map(evaluate, range(220000, 228000), chunksize=7), 1):
            out.append(v)
            if i % 1000 == 0:
                print(i, round(time.perf_counter()-start, 1), flush=True)
    frame = pd.DataFrame(out)
    frame.to_csv(P/'S9_confirmation_trials.csv.gz', index=False)
    data, pairs = summarise(frame)
    data.to_csv(P/'S9_confirmation.csv', index=False, float_format='%.10g')
    pairs.to_csv(P/'S9_confirmation_contrasts.csv', index=False, float_format='%.10g')
    print(data.to_string(index=False), pairs.to_string(index=False), sep='\n')
