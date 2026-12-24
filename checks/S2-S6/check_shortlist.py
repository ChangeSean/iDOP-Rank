"""Reconstruct movements under a fixed input, from Table S2. No phenotype enters the ranking."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
def save(tab,name):
 path=P/name
 if '--write' in sys.argv:tab.to_csv(path,index=False,float_format='%.12g')
 ref=pd.read_csv(path)
 pd.testing.assert_frame_equal(tab.reset_index(drop=True),ref,check_dtype=False,check_exact=False,atol=1e-10,rtol=1e-9)
x=pd.read_csv(P/'S2_nodes.csv').dropna(subset=['idop_rank_position']).copy()
summary=[]; detail=[]
for (study,context),a in x.groupby(['study','context']):
 a=a.copy()
 k=int(np.ceil(len(a)/10))
 pre=a.relative_input_rank<=k
 post=a.idop_rank_position<=k
 outside=(a.degree_best>k)&(a.pagerank_best>k)
 hit=a.hit.eq(True)
 for j in ['idop_rank_position','relative_input_rank']:
  assert sorted(a[j])==list(range(1,len(a)+1))
 a['quota']=k
 a['status']=np.select([pre&post,~pre&post,pre&~post],['retained','entered','exited'],'outside')
 a['outside_both']=outside
 a['gain']=a.relative_input_rank-a.idop_rank_position
 a['passed']=0;a['passed_by']=0
 for i,r in a[pre|post].iterrows():
  a.loc[i,'passed']=int(((a.relative_input_rank<r.relative_input_rank)&(a.idop_rank_position>r.idop_rank_position)).sum())
  a.loc[i,'passed_by']=int(((a.relative_input_rank>r.relative_input_rank)&(a.idop_rank_position<r.idop_rank_position)).sum())
 assert ((a.loc[pre|post,'passed']-a.loc[pre|post,'passed_by'])==a.loc[pre|post,'gain']).all()
 detail.append(a[pre|post])
 assert pre.sum()==post.sum()==k
 for lab,z in [('retained',pre&post),('entered',(~pre)&post),('exited',pre&(~post))]:
  summary.append(dict(study=study,context=context,pool=len(a),quota=k,status=lab,n=z.sum(),screen_hits=(hit&z).sum(),outside_both=(z&outside).sum(),outside_both_hits=(z&outside&hit).sum(),screen_hit_names='|'.join(sorted(a.loc[z&hit,'symbol'])) or np.nan))
z=pd.concat(detail)
z=z[['study','context','gene','symbol','quota','degree','relative_input_rank','idop_rank_position','gain','passed','passed_by','status','outside_both','degree_best','pagerank_best','ppr_rank','symmetric_rank','log_idop_rank','hit','p_relative','received','sent','net','idop_score']].sort_values(['study','context','idop_rank_position'])
for col in ['relative_input_rank','idop_rank_position','gain','degree_best','pagerank_best','ppr_rank','symmetric_rank','log_idop_rank']:z[col]=z[col].astype(int)
s=pd.DataFrame(summary)
save(z,'S5_fixed_input.csv');save(s,'S5_fixed_input_counts.csv')
print(s.groupby(['study','status'])[['n','screen_hits','outside_both','outside_both_hits']].sum().to_string())
print(z[(z.context.eq('Head and Neck')&z.symbol.eq('CRKL'))|(z.context.eq('Skin')&z.symbol.eq('TSG101'))|(z.context.eq('Disomes')&z.symbol.eq('RFS1'))][['symbol','passed','passed_by','gain']].to_string(index=False))

