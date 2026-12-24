"""Verify the relative-change analysis in Tables S2–S6.

Run python -B check_real.py after extracting the tables together with ranking.py.
The optional --write argument regenerates the S3/S4 summaries, S5 lists and
S5 transfers. None of the data files are modified in the default mode.
"""
from pathlib import Path
import os,sys
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.stats import rankdata
from ranking import graph,idop_rank,scores
P=Path(__file__).resolve().parent
Y='Natural isolates'; H='ProCan'
def read(k):
    return pd.read_csv(P/(k+'.csv'),float_precision='round_trip',low_memory=False,keep_default_na=False,na_values=[''])
def compare(x,y):
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),rtol=2e-9,atol=1e-10,equal_nan=True)
def emit(k,expected):
    if '--write' in sys.argv:
        expected.to_csv(P/(k+'.csv'),index=False)
    actual=read(k)
    assert list(expected.columns)==list(actual.columns) and len(expected)==len(actual),k
    for col in expected:
        if pd.api.types.is_numeric_dtype(expected[col]):compare(expected[col],actual[col])
        else:
            a=actual[col].fillna('').astype(str).to_numpy()
            e=expected[col].fillna('').astype(str).to_numpy()
            np.testing.assert_array_equal(a,e,err_msg=k+' '+col)
    print('Verified',k,len(actual),flush=True)
def ge_average(g,p):
    B=g.maximum(g.T)
    d=np.asarray(B.sum(0)).ravel()
    L=sparse.diags(d)-B
    vals=[]
    for a in [.9,.75,.50,.25,.10]:
        lam=(1/a-1)/np.median(d)
        f=spsolve((sparse.eye(len(d))+lam*L).tocsc(),p)
        vals.append(rankdata(-f,method='average'))
    return -np.mean(vals,axis=0)
def ap(y,v):
    # Evaluate each distinct score threshold with all ties included.
    if not y.sum():return np.nan
    idx=np.argsort(-v,kind='stable')
    ends=np.flatnonzero(np.r_[np.diff(v[idx])!=0,True])
    tp=y[idx].cumsum()[ends]
    return np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/tp[-1]
def cutoff(df,k):
    return (df.degree_best>k)&(df.pagerank_best>k)
def near(x):
    return rankdata(-np.asarray(x),method='ordinal')
def check():
    assert __debug__, 'Use Python with assertions enabled.'
    nodes=read('S2_nodes')
    assert not nodes.duplicated(['study','context','gene']).any() and len(nodes)==34372
    assert len(read('S2_coverage').query('use'))==18
    ph=read('S2_phenotypes')
    n=nodes[nodes.low&nodes.evaluable]
    assert len(n)==17147 and len(ph)==105
    true=n[n.hit.eq(True)].set_index(['study','context','gene']).sort_index()
    pe=ph.set_index(['study','context','gene']).sort_index()
    assert pe.index.equals(true.index)
    compare(pe[['n_ko','n_other','n_disomes','n_negative_disomes']],true[['n_ko','n_other','n_disomes','n_negative_disomes']])
    yh=pe.loc[Y]
    assert (yh.n_disomes>=4).all() and (yh.n_negative_disomes>=3).all()
    hp=pe.loc[H]
    assert hp.median_ko.le(-.5).all() and hp['diff'].le(-.2).all() and hp.q.lt(.05).all()
    compare(hp.median_ko-hp.median_other,hp['diff'])
    ym=nodes.query('study==@Y and evaluable')
    assert ym.hit.eq(ym.n_negative_disomes.ge(3)).all() and ym.n_disomes.ge(4).all()
    compare(abs(nodes.mean_a-nodes.mean_b)/nodes.mean_b,nodes.p_relative)
    compare((nodes.mean_a-nodes.mean_b)/nodes.mean_b,nodes.signed_relative)
    compare(abs(nodes.signed_log2),nodes.p_log)
    compare(nodes.p_log/nodes.log_sd,nodes.p_standardized)
    x=nodes[nodes.study.eq(Y)]
    compare(x.n_a+x.n_b-x.n_strata-1,x.log_df)
    compare(np.sqrt(x.residual_ss/x.log_df),x.log_sd)
    x=nodes[nodes.study.eq(H)]
    compare(x.n_a+x.n_b-2,x.log_df)
    compare(x.log_mean_a-x.log_mean_b,x.signed_log2)
    compare(np.sqrt(((x.n_a-1)*x.log_sd_a**2+(x.n_b-1)*x.log_sd_b**2)/x.log_df),x.log_sd)
    edges={Y:read('S2_edges_yeast'),H:read('S2_edges_human')}
    cols={'degree':'degree_rank','pagerank':'pagerank_rank','idop_rank':'idop_rank_position','ppr':'ppr_rank','symmetric':'symmetric_rank','ge_fixed':'ge_fixed_rank','ge_average':'ge_average_rank'}
    contexts=[];methods=[];transfers=[];nominations=[];listing=[];sensitivity=[]
    cases=read('S5_edge_removal')
    for (study,ctx),a in nodes.groupby(['study','context']):
        t=a.set_index('gene').sort_index()
        g=graph(t.index,edges[study])
        yeast=study==Y
        assert (len(t),g.nnz)==((1576,46316) if yeast else (1822,42542))
        mask=(t.low&t.evaluable).to_numpy()
        tr=t.loc[mask].copy()
        n=len(tr)
        assert n==(461 if yeast else 927)
        k=(n+9)//10
        base=dict(study=study,context=ctx)
        y=tr.hit.to_numpy(dtype=bool)
        m=int(y.sum())
        for prefix,pkey in [('', 'p_relative'),('log_','p_log'),('standardized_','p_standardized')]:
            p=t[pkey].to_numpy()
            v,received,sent=scores(g,p)
            f=v['idop_rank']
            compare(f.sum(),p.sum());compare(f,p+received-sent)
            compare(v['degree'],t.degree)
            assert np.array_equal(t.low,t.degree.le(t.degree.median()))
            if yeast:
                v['ge_fixed']=v['symmetric']
                v['ge_average']=ge_average(g,p)
            if not prefix:
                compare(f,t.idop_score);compare(received,t.received);compare(sent,t.sent)
                compare(received-sent,t.net)
                compare(near(p[mask]),tr.relative_input_rank)
                for method in ['degree','pagerank']:
                    compare(rankdata(-v[method][mask],method='min'),tr[method+'_best'])
                if yeast:
                    alt=idop_rank(g,t.p_stratum_relative.to_numpy())[0]
                    compare(near(alt[mask]),tr.stratum_relative_rank)
            else:
                compare(f[mask],tr[prefix+'score'])
                compare(received[mask],tr[prefix+'received'])
                compare(sent[mask],tr[prefix+'sent'])
            for method,values in v.items():
                if prefix and method in ['degree','pagerank']:continue
                col=cols[method] if not prefix else prefix+('idop_rank' if method=='idop_rank' else cols[method])
                vals=values[mask];rr=near(vals)
                compare(rr,tr[col])
                chosen=(rr<=k)
                h=tr.loc[chosen&y].sort_values(col)
                altids='|'.join(h.symbol)
                row=dict(**base,method=method,pool=n,positives=m,k=k,hits=len(h),symbols=altids,average_precision=ap(y,vals))
                if not prefix:methods.append(row)
                else:sensitivity.append(dict(input_name=prefix[:-1],**row))
        p=t.p_relative.to_numpy();f=t.idop_score.to_numpy()
        for pct in [5,10,15]:
            cut=(n*pct+99)//100
            outside=cutoff(tr,cut)
            chosen=tr.idop_rank_position.le(cut)
            ex=chosen&outside
            h=tr.loc[chosen&y].sort_values('idop_rank_position')
            contexts.append(dict(**base,pct=pct,low=n,low_positives=m,open=cut,
                **{'added_'+method:int((tr[cols[method]].le(cut)&y).sum()) for method in ['idop_rank','degree','pagerank','ppr','symmetric']},
                random_low_expected=cut*m/n,exclusive_n=int(ex.sum()),exclusive_hits=int((ex&y).sum()),
                exclusive_names='|'.join(h.loc[outside.loc[h.index],'symbol']),random_exclusive_expected=int(ex.sum())*m/n))
            for gene,row in h.iterrows():
                listing.append(dict(**base,pct=pct,k=cut,gene=gene,symbol=row.symbol,pool=n,degree=int(row.degree),degree_best=int(row.degree_best),
                        pagerank_best=int(row.pagerank_best),outside_both=bool(outside[gene]),idop_rank_position=int(row.idop_rank_position),
                        relative_input_rank=int(row.relative_input_rank),ppr_rank=int(row.ppr_rank),symmetric_rank=int(row.symmetric_rank),
                        log_idop_rank=int(row.log_idop_rank),standardized_idop_rank=int(row.standardized_idop_rank),p_relative=row.p_relative,
                        idop_score=row.idop_score,received=row.received,sent=row.sent,net=row.net))
        show=tr[['log_idop_rank','standardized_idop_rank','idop_rank_position']].min(axis=1).le(k)
        show|=tr.idop_rank_position.le((n*15+99)//100)&y
        for gene,row in tr.loc[show].sort_values('idop_rank_position').iterrows():
            cur=bool(row.idop_rank_position<=k);log=bool(row.log_idop_rank<=k);std=bool(row.standardized_idop_rank<=k)
            nominations.append(dict(**base,gene=gene,symbol=row.symbol,k=k,selected_relative=cur,selected_log=log,selected_standardized=std,
                   outside_both=bool(row.degree_best>k and row.pagerank_best>k),hit=bool(row.hit),
                   degree_best=int(row.degree_best),pagerank_best=int(row.pagerank_best),relative_input_rank=int(row.relative_input_rank),
                   idop_rank_position=int(row.idop_rank_position),ppr_rank=int(row.ppr_rank),symmetric_rank=int(row.symmetric_rank),
                   log_idop_rank=int(row.log_idop_rank),standardized_idop_rank=int(row.standardized_idop_rank),
                   p_relative=row.p_relative,idop_score=row.idop_score,received=row.received,sent=row.sent,net=row.net))
        chosen_idx=t.index.get_indexer(tr.index[show])
        tar,src=g.nonzero()
        flow=.1*np.maximum(f[src]-f[tar],0)
        compare(np.bincount(tar,flow,minlength=len(t)),t.received)
        compare(np.bincount(src,flow,minlength=len(t)),t.sent)
        for side,ends in [('received',tar),('sent',src)]:
            active=(flow>0)&np.isin(ends,chosen_idx)
            own=ends[active];i=src[active];j=tar[active]
            transfers.append(pd.DataFrame(dict(**base,gene=t.index[own],symbol=t.symbol.to_numpy()[own],source=t.index[i],target=t.index[j],
                          source_symbol=t.symbol.to_numpy()[i],target_symbol=t.symbol.to_numpy()[j],source_score=f[i],target_score=f[j],flow=flow[active],side=side)))
        for row in cases.loc[cases.context==ctx].itertuples():
            i=t.index.get_loc(row.gene)
            ids=[] if row.removed_sources=='none' else row.removed_sources.split('|')
            js=t.index.get_indexer(ids);assert len(js)==row.removed_count and (js>=0).all()
            assert all(g[i,j]==1 and f[j]>f[i] for j in js)
            share=(.1*sum(f[j]-f[i] for j in js)/t.received.iloc[i]) if len(js) else 0.
            compare(share,row.share_of_baseline_inflow)
            B=g.tolil()
            for j in js:B[i,j]=0
            ff,ii,oo=idop_rank(B.tocsr(),p)
            compare([ff[i],ii[i],oo[i]],[row.score,row.received,row.sent])
            assert near(ff[mask])[tr.index.get_loc(row.gene)]==row.rank
    summary=pd.DataFrame(contexts)
    emit('S3_contexts',summary)
    emit('S3_studies',summary.drop(columns=['context','exclusive_names']).groupby(['study','pct'],as_index=False).sum())
    emit('S4_methods',pd.DataFrame(methods))
    emit('S4_sensitivity',pd.DataFrame(sensitivity))
    emit('S5_hits',pd.DataFrame(listing))
    nom=pd.DataFrame(nominations)
    emit('S5_nominations',nom)
    flow=pd.concat(transfers,ignore_index=True).sort_values(['study','context','gene','side','source','target']).reset_index(drop=True)
    emit('S5_transfers',flow)
    for r in read('S3_changes').itertuples():
        sub=nom[nom.study==r.study]
        if r.context!='18 lineages':sub=sub[sub.context==r.context]
        A=sub.selected_relative; B=sub.selected_log; C=sub.selected_standardized
        assert A.sum()==B.sum()==C.sum()==r.slots
        compare([(A&B).sum(),(A&~B).sum(),(B&~A).sum(),(A&~B&sub.outside_both).sum(),(A&~B&~C).sum(),
                 (A&B&sub.hit).sum(),(A&~B&sub.hit).sum(),(B&~A&sub.hit).sum()],
                [r.retained,r.entered,r.left,r.entered_outside,r.entered_vs_log_and_standardized,r.hit_retained,r.hit_entered,r.hit_left])
    assays=read('S5_disomes')
    assert np.array_equal(assays.negative,assays[['score_1','score_2','score_3']].lt(0).sum(axis=1).ge(2)&assays.mean_score.lt(-.1))
    for gene,sub in assays.groupby('gene'):
        val=nodes.loc[nodes.gene.eq(gene)&nodes.study.eq(Y)].iloc[0]
        assert sub.negative.sum()==val.n_negative_disomes and len(sub)==val.n_disomes
    ko=read('S5_patient_counts')
    assert (ko.ko_at_most_minus_half<=ko.n_ko).all() and (ko.others_at_most_minus_half<=ko.n_other).all()
    compare(ko.median_ko-ko.median_other,ko['diff'])
    assert np.array_equal(ko.hit,ko.median_ko.le(-.5)&ko['diff'].le(-.2)&ko.q.lt(.05))
    boot=read('S6_resampling')
    assert len(boot)==4*927 and not boot.duplicated(['context','gene']).any()
    ix=nodes[nodes.study==H].set_index(['context','gene']).loc[pd.MultiIndex.from_frame(boot[['context','gene']])]
    compare(ix.idop_rank_position,boot.relative_rank)
    compare(ix.log_idop_rank,boot.log_rank)
    for col in boot.columns:
        if col.endswith('_of_500'):assert boot[col].between(0,500).all()
    assert boot.entered_of_500.le(boot.relative_selected_of_500).all()
    assert (boot.relative_p025.le(boot.relative_median)&boot.relative_median.le(boot.relative_p975)).all()
    st=read('S6_strata')
    assert len(st)==461*26 and not st.duplicated(['gene','omitted_lineage','omitted_ploidy']).any()
    wide=st.groupby('gene').leave_out_rank.agg(['min','median','max','size',lambda r:r.le(47).sum()])
    summary=read('S6_strata_summary').set_index('gene').loc[wide.index]
    compare(wide,summary[['best','median','worst','omissions','selected']])
    compare(summary.relative_rank,nodes[nodes.study==Y].set_index('gene').loc[wide.index,'idop_rank_position'])
    print('Verified S2–S6 data, primary and sensitivity rankings, score balances and edge removals.')
if __name__=='__main__':check()
