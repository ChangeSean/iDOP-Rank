"""Check the robustness archive without importing the generator or the scoring code.

Run python verify_grid.py [--supplement /path/to/supplement]. Without the
optional S1 archive, only the exported arrays and trial rows are needed.
Use --prefix NAME to inspect a partial run made with run_grid.py --prefix NAME.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
from hashlib import sha256
from argparse import ArgumentParser
import csv
import gzip
import itertools
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
N = 80
METHODS = ('idop_rank','ppr','symmetric','degree_in_pool','pagerank','degree_extension')
IDS = ['g%03d' % i for i in range(N)]
TIE = np.argsort(np.argsort([sha256(g.encode()).hexdigest() for g in IDS]))
K = np.eye(N)
LEVELS = (0.5, 1.0, 2.0)
SIZES = (60, 120, 240)

def require(test, *args):
    if not test:
        raise ValueError(' '.join(str(x) for x in args))

def members(s):
    return [int(i[1:]) for i in s.split('|') if i]

def table(p):
    with (gzip.open if p.suffix == '.gz' else open)(p, 'rt', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)

def s1_files(sup):
    graphs = np.zeros((100, 2, N, N), bool)
    for r in table(sup/'inputs/simulation_edges.csv.gz'):
        graphs[int(r['seed']), int(r['graph']=='inferred'), int(r['target'][1:]), int(r['source'][1:])] = True
    truth = np.full((100, N, 3), np.nan)
    for r in table(sup/'inputs/simulation_nodes.csv.gz'):
        truth[int(r['seed']), int(r['gene'][1:])] = [float(r['abundance']),float(r['ko_effect']),int(r['eligible']=='True')]
    outcomes = {(int(r['seed']),r['method']):r for r in table(sup/'tables/Table_S1_simulations.csv') if r['scoring_graph']=='inferred'}
    require(len(outcomes)==600 and np.isfinite(truth).all(), 'Incomplete S1 reference')
    return graphs,truth,outcomes

def direct_score(A,p):
    # Solve on the set of active directed edges instead of taking gradient steps.
    def solve_lap(U):
        return np.linalg.solve(K + .1*(np.diag(U.sum(1))-U), p)
    sym = solve_lap(A | A.T)
    val = p
    for _ in range(80):
        active = A & (val[None,:] > val[:,None])
        val = solve_lap(active | active.T)
        transfer = .1*A*np.maximum(val[None,:]-val[:,None],0.)
        if np.max(np.abs(val - p - transfer.sum(1) + transfer.sum(0))) < 2e-12:
            break
    else:
        raise ArithmeticError('Unresolved one-sided optimum')
    require(abs(np.sum(val-p)) < 1e-9,'Loss of total score')
    # Normalize the uncompleted walk resolvent. This returns dangling mass
    # to the corresponding restart vector for each of the two walks.
    P = A/np.maximum(1,A.sum(0))
    walks = np.linalg.solve(K-.85*P,np.column_stack((np.ones(N),p)))
    pr,ppr = (walks/walks.sum(0)).T
    return dict(idop_rank=val, symmetric=sym, pagerank=pr, ppr=ppr)

def validate(row, A, B, p, effects, eligible, s1):
    seed = int(row['seed'])
    label = (seed,row['fit_n'],row['score_n'],row['density_mult'],row['noise_mult'])
    def check(test,*args):
        require(test,label,*args)
    def number(k,v):
        check(abs(float(row[k])-v)<1e-10,k,row[k],v)
    def same(k,v):
        check(set(members(row[k]))==set(v) and len(members(row[k]))==len(v),k,row[k],v)
    def rank(candidates,s):
        return candidates[np.lexsort((TIE[candidates],-s[candidates]))]

    check(row['series']==('original' if seed<100 else 'replication'),'series')
    check(not A.diagonal().any() and not B.diagonal().any(),'loop')
    number('log2_sigma',float(row['noise_mult'])*.065)
    number('generated_edges',A.sum())
    number('inferred_edges',B.sum())
    number('density',A.sum()/6320.)
    number('edge_precision',(A & B).sum()/max(1,B.sum()))
    number('edge_recall',(A & B).sum()/A.sum())
    td = A.sum(1)+A.sum(0)
    degree = B.sum(1)+B.sum(0)
    number('true_median',np.median(td))
    number('inferred_median',np.median(degree))
    candidates = np.flatnonzero(eligible)
    check(len(candidates)==72,'eligibility')
    hits = np.zeros(N,bool)
    hits[candidates[np.argsort(-effects[candidates],kind='stable')[:8]]] = True
    low = td<=np.median(td)
    target = hits & low
    ordered = rank(candidates,degree)
    hubs = ordered[:6]
    pool = ordered[(degree[ordered]<=np.median(degree)) & ~np.isin(ordered,hubs)]
    same('hub_ids',hubs)
    same('pool_ids',pool)
    same('eligible_hit_ids',np.where(hits)[0])
    same('true_low_hit_ids',np.where(target)[0])
    number('n_pool',len(pool))
    number('n_true_low',low[candidates].sum())
    number('possible_hits',target.sum())
    number('available',target[pool].sum())
    number('max_recoverable',min(2,target[pool].sum()))
    number('expected_random',2*target[pool].mean())
    scores = direct_score(B,p)
    pairs = {m:rank(pool,score)[:2] for m,score in scores.items()}
    pairs.update(degree_in_pool=pool[:2],degree_extension=ordered[6:8])
    f = pairs['idop_rank']
    fh = set(f[target[f]])
    for method,z in pairs.items():
        match = z[target[z]]
        same(method+'_ids',z)
        same(method+'_hit_ids',match)
        number(method,len(match))
        number(method+'_all_hits',hits[z].sum())
        number(method+'_shared',len(set(match)&fh))
    number('joint_missed',len(fh-set(pairs['degree_in_pool'])-set(pairs['pagerank'])))
    number('idop_rank_actual_low',low[f].sum())
    # Minimum ranks within the pool, computed from counts of strictly higher scores.
    def missed(v):
        v = v[pool]
        return (v[:,None]>v[None,:]).sum(0)>=2
    outside = pool[missed(degree)&missed(scores['pagerank'])]
    outside_f = set(outside)&set(f)
    number('outside_n',len(outside_f))
    number('outside_hits',len(outside_f&fh))
    same('outside_ids',outside_f&fh)
    number('pool_outside',len(outside))
    number('expected_random_outside',2*target[outside].sum()/len(pool))
    number('matched_expected_outside',len(outside_f)*target[outside].mean() if len(outside) else 0.)
    if s1 is not None:
        G, ref, results = s1
        check(np.array_equal(G[seed,0],A) and np.array_equal(G[seed,1],B),'S1 edges')
        check(np.array_equal(ref[seed,:,2],eligible),'S1 eligibility')
        check(np.max(abs(ref[seed,:,0]-p))<1e-12 and np.max(abs(ref[seed,:,1]-effects))<1e-12,'S1 contrast / KO')
        for m in METHODS:
            s = results[seed,m]
            same('hub_ids',members(s['hub_genes']))
            same(m+'_ids',members(s['added_genes']))
            same(m+'_hit_ids',members(s['true_low_added_genes']))
            number(m,int(s['true_low_added_hits']))
            number(m+'_all_hits',int(s['added_hits']))
            number(m+'_shared',int(s['shared_true_low']))
        number('outside_hits',int(results[seed,'idop_rank']['outside_both_true_low_hits']))
        number('outside_n',int(results[seed,'idop_rank']['outside_both_n']))
    return [int(row[k]) for k in METHODS+('outside_hits',)]

def run(args):
    output = []
    def note(s):
        output.append(s)
        print(s,flush=True)
    ref = s1_files(args.supplement) if args.supplement else None
    with np.load(ROOT/(args.prefix+'_arrays.npz'),allow_pickle=False) as archive:
        seeds = archive['seed']
        demand = {'generating_bits':(3,800),'inferred_bits':(27,800),'effects':(3,80),'priors':(45,80),'eligible':(3,80)}
        arrays = {k:archive[k] for k in demand}
    require(np.all(np.diff(seeds)==1),'seed order')
    for k,shape in demand.items():
        require(arrays[k].shape==(len(seeds),)+shape and np.isfinite(arrays[k]).all(),'invalid array',k)
    trials = iter(table(ROOT/(args.prefix+'_trials.csv.gz')))
    reference_rows = []
    sums = dict()
    for si,seed in enumerate(seeds):
        last = None
        row_index = 0
        for di,dm in enumerate(LEVELS):
            A = np.unpackbits(arrays['generating_bits'][si,di]).reshape(N,N).astype(bool)
            require(last is None or not (last & ~A).any(),'density not nested',seed)
            last = A
            eligible = arrays['eligible'][si,di]
            require((arrays['eligible'][si,0]==eligible).all(),'reporters',seed)
            effects = arrays['effects'][si,di]
            priors = dict()
            for ni,n in enumerate(SIZES):
                for qi,noise in enumerate(LEVELS):
                    B = np.unpackbits(arrays['inferred_bits'][si,9*di+3*ni+qi]).reshape(N,N).astype(bool)
                    for nt in ([48] if n==120 else [48,2*n//5]):
                        r=next(trials)
                        require((int(r['seed']),float(r['density_mult']),int(r['fit_n']),int(r['score_n']),float(r['noise_mult']))==(seed,dm,n,nt,noise),'ordering',seed,row_index)
                        p = arrays['priors'][si,row_index]
                        row_index += 1
                        require(np.array_equal(priors.setdefault((noise,nt),p),p),'contrast drift',seed)
                        is_ref = seed<100 and dm==noise==1 and n==120
                        vals = validate(r,A,B,p,effects,eligible,ref if is_ref else None)
                        if is_ref:
                            reference_rows.append(vals)
                        for variant,ok in [('fixed',nt==48),('scaled',nt==2*n//5)]:
                            if ok:
                                sums.setdefault((variant,r['series'],n,dm,noise),[]).append(vals)
        require(row_index==45,'not 45 trials for seed',seed)
    require(next(trials,None) is None,'extra trials')
    note(f'{len(seeds)} seed families, {27*len(seeds)} inferred graphs, {45*len(seeds)} unique trial rows checked.')
    note('All six nomination rules, common pool, KO labels, graph degrees, overlaps, random expectations and best-tie exclusions agree with stored arrays.')
    note('One-sided scores checked via the active linear system. PageRanks checked by direct normalized resolvents. Undirected scores checked by a Laplacian solve.')
    note('Labels and outcomes do not enter the score solves. The two panel designs share their central sample-size cells.')
    note(('External S1 comparison passed' if ref else 'Internal checks only, S1 not supplied')+f' ({len(reference_rows)} central original trials).')
    if reference_rows:
        note('Original central cell: '+', '.join(f'{m}={v}' for m,v in zip(METHODS+('outside_hits',),np.sum(reference_rows,axis=0))))
    for key in sorted(set((k[0],k[1]) for k in sums)):
        block = [a for k,a in sums.items() if k[:2]==key]
        require(len(block)==27 and len({len(a) for a in block})==1,'incomplete cells')
        counts=np.sum(np.asarray(block),axis=1)
        note(f'{key[0]} {key[1]} / 27 cells, {len(block[0])} networks each. Ranges: '+', '.join(f'{m}={v.min()}..{v.max()}' for m,v in zip(METHODS+('outside_hits',),counts.T)))
    (ROOT/'verification.txt').write_text('\n'.join(output)+'\n',encoding='utf8')

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--prefix',default='study')
    parser.add_argument('--supplement',type=Path,help='Directory containing inputs/ and tables/ for original S1')
    with threadpool_limits(limits=1):
        run(parser.parse_args())
