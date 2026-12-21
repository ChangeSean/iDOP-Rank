"""Use iDOP-Rank to nominate hubs and low-degree proteins without knockout labels."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ranking import graph, idop_rank

ROOT = Path(__file__).resolve().parent

def nominate(links, priors, hubs, low, out):
    if min(hubs, low)<0 or hubs+low<1:
        raise ValueError("Choose nonnegative quotas with a positive sum.")
    a = pd.read_csv(priors, dtype={'gene':str}, keep_default_na=False, float_precision='round_trip')
    if not {'gene','abundance'}.issubset(a):
        raise ValueError("The prior file needs gene and abundance columns.")
    if a.gene.eq('').any() or not a.gene.is_unique:
        raise ValueError("Each node needs one unique, non-empty gene ID.")
    a = a.set_index('gene').sort_index()
    a = a[[c for c in ['symbol','abundance','eligible'] if c in a]].copy()
    if 'eligible' not in a:
        a['eligible'] = 1
    if not a.eligible.isin([0,1]).all():
        raise ValueError("eligible must be coded as 0 or 1.")
    p = pd.to_numeric(a.abundance).to_numpy(dtype=float)
    if not np.isfinite(p).all() or np.min(p)<0 or np.max(p)==0:
        raise ValueError("Abundance contrasts must be finite and nonnegative with at least one positive value.")
    a['abundance'] = p
    e = pd.read_csv(links,dtype=str,keep_default_na=False,usecols=['source','target'])
    if not len(e):
        raise ValueError("Provide a directed edge list with at least one edge.")
    g = graph(a.index,e)
    a['indegree'],a['outdegree'] = g.getnnz(axis=1),g.getnnz(axis=0)
    a['degree'] = a.indegree+a.outdegree
    a['low'] = a.degree<=a.degree.median()
    a['idop_rank'],a['received'],a['sent'] = idop_rank(g,p)
    a['net'] = a.received-a.sent
    e['source_score'] = e.source.map(a.idop_rank)
    e['target_score'] = e.target.map(a.idop_rank)
    e['transfer'] = .1*np.maximum(e.source_score-e.target_score,0.)
    eligible = a[a.eligible==1]
    high = eligible[~eligible.low].sort_values('degree',ascending=False,kind='stable')
    pool = eligible[eligible.low].sort_values('idop_rank',ascending=False,kind='stable')
    if len(high)<hubs or len(pool)<low:
        raise ValueError(f"Available above median: {len(high)}. Available at or below median: {len(pool)}.")
    a.loc[pool.index,'low_idop_rank_position'] = np.arange(1,len(pool)+1)
    a.loc[high.index,'hub_rank'] = np.arange(1,len(high)+1)
    a['selected_as'] = ''
    a.loc[high.index[:hubs],'selected_as'] = 'hub'
    a.loc[pool.index[:low],'selected_as'] = 'low_degree'
    selection = a.loc[high.index[:hubs].append(pool.index[:low])]
    out.mkdir(exist_ok=True,parents=True)
    a.to_csv(out/'scores.csv')
    selection.to_csv(out/'nominations.csv')
    e.to_csv(out/'transfers.csv.gz',index=False)
    print(f"Processed {g.shape[0]} nodes and {g.nnz} directed edges. Selected {hubs} hubs and {low} low-degree proteins.")

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edges',type=Path,help='CSV with source,target')
    parser.add_argument('--prior',type=Path,help='CSV with gene,abundance and optional symbol,eligible')
    parser.add_argument('--hubs',type=int,help='Number of positions above median degree')
    parser.add_argument('--low',type=int,help='Number of positions at or below median degree')
    parser.add_argument('--out',type=Path,default=ROOT/'example_output')
    args=parser.parse_args()
    settings=[args.edges,args.prior,args.hubs,args.low]
    if all(v is None for v in settings):
        settings=[ROOT/'inputs/isolates_edges.csv.gz', ROOT/'inputs/example_prior.csv',141,47]
    elif any(v is None for v in settings):
        parser.error("Provide all of --edges, --prior, --hubs and --low or run the built-in example.")
    nominate(*settings,args.out)
