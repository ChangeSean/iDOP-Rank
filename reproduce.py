"""Regenerate Tables S1-S6 from the included graph, contrast and phenotype files."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as bh
from ranking import graph, scores
from simulation import simulation

ROOT = Path(__file__).resolve().parent
INPUT = ROOT/'inputs'
DATASETS = {'isolates':'Natural isolates','procan':'ProCan'}
BASE = ['idop_rank','degree','pagerank','ppr','symmetric']
BUDGETS = [5,10,15]

def labels(a, key):
    """Derive evaluation flags from summaries, independently of prioritization."""
    a = a.copy()
    if key=='procan':
        valid = (a.n_ko>=10) & (a.n_other>=50) & a.p.notna()
        a.loc[valid,'q_all'] = bh(a.loc[valid,'p'].to_numpy())
        a.loc[valid,'q'] = a[valid].groupby('context').p.transform(lambda p: bh(p.to_numpy()))
        a['diff'] = a.median_ko-a.median_other
        hit = (a.median_ko<=-.5)&(a['diff']<=-.2)&(a.q<.05)
    elif key=='isolates':
        valid = a.n_disomes>=4
        hit = a.n_negative_disomes>=3
    else:
        raise ValueError(f'Unknown proteomic study {key!r}')
    a['evaluable'] = valid
    a['hit'] = hit.astype('boolean').where(valid)
    return a

def ap(d,m):
    """Average precision with all ties entering together."""
    if not d.hit.sum():
        return np.nan
    counts = d.groupby(m).hit.agg(['size','sum']).sort_index(ascending=False).astype(float)
    return (counts['sum']*counts['sum'].cumsum()/counts['size'].cumsum()).sum()/counts['sum'].sum()

def bounds(high, k):
    value = high.degree.iloc[k-1]
    tied = high[high.degree==value]
    above = high[high.degree>value]
    slots = k-len(above)
    fixed = int(above.hit.sum())
    return (fixed+max(0,slots-int((~tied.hit).sum())),
            fixed+min(slots,int(tied.hit.sum())), fixed+slots*tied.hit.mean())

def rank_field(method):
    return 'idop_rank_position' if method == 'idop_rank' else method + '_rank'

def evaluate(t,edges,methods,bags):
    b = t[t.evaluable].sort_index()
    high = b.sort_values('degree',ascending=False,kind='stable')
    low = b[b.low]
    label = dict(study=t.study.iat[0],context=t.context.iat[0])
    for m in methods:
        t.loc[low.index,rank_field(m)] = low[m].rank(method='first',ascending=False).astype(int)
    t.loc[low.index,'degree_best'] = low.degree.rank(method='min',ascending=False)
    shortlist = t.loc[low.index]
    for m in methods:
        hits = shortlist[shortlist[rank_field(m)]<=int(np.ceil(.1*len(low)))].sort_values(rank_field(m))
        z = hits[hits.hit]
        bags['methods'].append(dict(**label,method=m,pool=len(low),positives=low.hit.sum(),
            k=len(hits),hits=len(z),symbols='|'.join(z.symbol),average_precision=ap(low,m)))
    for pct in BUDGETS:
        k = (len(low)*pct+99)//100
        assert not high.head(4*k).low.any()
        held = int(high.iloc[:3*k].hit.sum())
        tail = high.iloc[3*k:4*k]
        removed = int(tail.hit.sum())
        a,bound_a,base = bounds(high,3*k)
        c,bound_c,full = bounds(high,4*k)
        study = dict(**label,pct=pct)
        row = dict(**study,n=len(b),low=len(low),low_positives=int(low.hit.sum()),
            total=4*k,retained=3*k,open=k,retained_hits=held,hubs=held+removed,
            displaced=removed,displaced_min=c-bound_a,displaced_max=bound_c-a,
            displaced_expected=full-base,random_low_expected=k*low.hit.mean())
        included = {}
        for m in BASE:
            z = shortlist[shortlist[rank_field(m)]<=k]
            assert len(z)==k
            included[m] = set(z.index)
            row['added_'+m] = int(z.hit.sum())
            row['total_'+m] = held+int(z.hit.sum())
        selected = shortlist.loc[sorted(included['idop_rank'])]
        for which,pool in [('displaced_hub',tail),('idop_rank_addition',selected)]:
            for gene,v in pool[pool.hit].iterrows():
                bags['exchanges'].append(dict(**study,which=which,gene=gene,symbol=v.symbol,
                    total_degree=v.degree,**{m:gene in ids for m,ids in included.items()}))
        extra = selected
        # Strict inequality excludes even a boundary tie in the comparator's favour.
        for m in ['degree','pagerank']:
            extra = extra[extra[m] < low[m].nlargest(k).min()]
        row['exclusive_n'] = len(extra)
        row['exclusive_hits'] = int(extra.hit.sum())
        row['exclusive_names'] = '|'.join(extra.loc[extra.hit,'symbol'])
        row['random_exclusive_expected'] = len(extra)*low.hit.mean()
        bags['contexts'].append(row)
        for gene,v in extra[extra.hit].iterrows():
            attrs = dict(**study,k=k,gene=gene,symbol=v.symbol)
            bags['focus'].append(dict(**attrs,pool=len(low),degree=v.degree,
               degree_best=v.degree_best,**{rank_field(m):v[rank_field(m)] for m in methods},
               abundance=v.abundance,idop_rank=v.idop_rank,received=v.received,sent=v.sent,net=v.net))
            e=edges[(edges.target==gene)|(edges.source==gene)]
            for link in e.itertuples():
                src = t.at[link.source,'idop_rank']
                trg = t.at[link.target,'idop_rank']
                bags['edges'].append(dict(**attrs,source=link.source,target=link.target,
                    source_score=src,target_score=trg,flow=.1*max(0.,src-trg),
                    side='received' if link.target==gene else 'sent'))
    bags['nodes'].append(t.reset_index())

def null_check(t, archive, key, bags):
    j = archive['context'].tolist().index(t.context.iat[0])
    r = archive['ranks']
    if r.ndim==3:
        r=r[:,j,:]
    names = archive['gene']
    # Natural isolates store ranks over all low-degree proteins. Restrict these
    # ranks to evaluable features before computing top-k counts.
    d = t.loc[names]
    assert d.low.all() and len(r)==251
    observed = d.idop_rank.rank(method='min',ascending=False).astype(int).to_numpy()
    np.testing.assert_array_equal(observed,r[0])
    null = r[1:]
    better = (null<=r[0]).sum(axis=0)
    p = (better+1)/251
    rr = pd.DataFrame(dict(study=d.study.iat[0],context=d.context.iat[0],gene=names,symbol=d.symbol.values,
            rank_pool=len(names),
            idop_rank_position=r[0],null_median=np.median(null,axis=0),as_good=better,p_rank=p))
    valid = d.evaluable.to_numpy()
    compressed = np.argsort(np.argsort(r[:,valid],axis=1),axis=1)+1
    k = (int(valid.sum())+9)//10
    count = ((compressed<=k)&d.loc[valid,'hit'].to_numpy(dtype=bool)).sum(axis=1)
    for pct in BUDGETS:
        quota = (int(valid.sum())*pct+99)//100
        rr.loc[valid,'selected_'+str(pct)] = (compressed[1:]<=quota).sum(axis=0)
    bags['null'].append(rr)
    bags['draws'].append(pd.DataFrame(dict(study=d.study.iat[0],context=d.context.iat[0],
                          draw=np.arange(251),k=k,idop_rank_hits=count)))

def empirical(output):
    bags = {k:[] for k in ['nodes','methods','contexts','exchanges','focus','edges','null','draws']}
    for key,study in DATASETS.items():
        print('Scoring',study,flush=True)
        arcs = pd.read_csv(INPUT/(key+'_edges.csv.gz'),float_precision='round_trip')
        nodes = pd.read_csv(INPUT/(key+'_nodes.csv.gz'),float_precision='round_trip')
        nodes = labels(nodes,key)
        with np.load(INPUT/(key+'_null.npz')) as arrays:
            archive = {n:arrays[n] for n in arrays.files}
        for context,t in nodes.groupby('context'):
            t = t.set_index('gene').sort_index().copy()
            assert t.index.is_unique
            t.insert(0,'study',study)
            g = graph(t.index,arcs)
            arcs['t_idx'] = t.index.get_indexer(arcs.target)
            arcs['s_idx'] = t.index.get_indexer(arcs.source)
            t['indegree'] = g.getnnz(axis=1)
            t['outdegree'] = g.getnnz(axis=0)
            values,inc,sent = scores(g,t.abundance.to_numpy(),arcs)
            for method,value in values.items():
                t[method] = value
            t['low'] = t.degree<=t.degree.median()
            t['received'], t['sent'], t['net'] = inc,sent,inc-sent
            evaluate(t,arcs,values,bags)
            null_check(t,archive,key,bags)
    s = pd.DataFrame(bags['contexts'])
    v = s.drop(columns=['context','exclusive_names']).groupby(['study','pct']).sum()
    checks = {'Natural isolates':[9,4,4,9,41,2],'ProCan':[53,23,8,38,1285,6]}
    for k,values in checks.items():
        np.testing.assert_array_equal(v.loc[(k,10),['hubs','displaced','added_idop_rank',
                 'total_idop_rank','exclusive_n','exclusive_hits']].values,values)
    methods = pd.DataFrame(bags['methods'])
    natural = methods[methods.study=='Natural isolates'].set_index('method')
    assert natural.loc['idop_rank','hits']==4 and natural.loc['ge_average','hits']==3
    assert natural.loc['weighted','hits']==4 and natural.loc['ppr','hits']==3
    np.testing.assert_array_equal(natural.loc[['idop_rank','pagerank','weighted'],'average_precision'].round(3),
                                  [.052,.054,.056])
    draws = pd.concat(bags['draws'],ignore_index=True)
    counts = draws.groupby(['study','draw']).idop_rank_hits.sum().unstack('study')
    assert int(counts.loc[1:,'Natural isolates'].eq(4).sum())==187
    assert int(counts.loc[1:,'ProCan'].ge(8).sum())==159
    null = pd.concat(bags['null'],ignore_index=True)
    null['q_rank'] = null.groupby('study').p_rank.transform(lambda a: bh(a.to_numpy()))
    focus = pd.DataFrame(bags['focus']).merge(
        null[['study','context','gene','selected_5','selected_10','selected_15','as_good','p_rank','q_rank']],
        on=['study','context','gene'],validate='many_to_one')
    focus['null_selected'] = focus.apply(lambda x: x['selected_'+str(x.pct)],axis=1)
    focus.drop(columns=['selected_5','selected_10','selected_15'],inplace=True)
    expected = {'Disomes':{'PSP1','TSA2'},'Head and Neck':{'CCT4','CRKL','ENO1'},
                'Lymphoid':{'CYC1','UQCRC1','UQCRC2'}}
    assert focus[focus.pct==10].groupby('context').symbol.agg(set).to_dict()==expected
    allnodes = pd.concat(bags['nodes'],ignore_index=True)
    allnodes.to_csv(output/'Table_S2_nodes.csv.gz',index=False)
    s.to_csv(output/'Table_S3_contexts.csv',index=False)
    v.to_csv(output/'Table_S3_studies.csv')
    methods.to_csv(output/'Table_S3_methods.csv',index=False)
    pd.DataFrame(bags['exchanges']).to_csv(output/'Table_S4_exchanged_hits.csv',index=False)
    focus.to_csv(output/'Table_S5_hits.csv',index=False)
    pd.DataFrame(bags['edges']).to_csv(output/'Table_S5_transfers.csv',index=False)
    null.to_csv(output/'Table_S6_null_ranks.csv.gz',index=False)
    draws.to_csv(output/'Table_S6_draws.csv.gz',index=False)
    print('S2-S6 verified for both studies.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'tables',
                        help='Output directory. Existing files of the same name are replaced.')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    simulation(INPUT,args.out)
    empirical(args.out)
