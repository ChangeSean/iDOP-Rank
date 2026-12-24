"""Verify the numbers for Figure 5 against the full tables."""
from pathlib import Path
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
def read(f):
 return pd.read_csv(P/f).set_index(['context','gene'])
rows=read('S5_human_examples.csv')
nodes=read('S2_nodes.csv')
pheno=read('S2_phenotypes.csv')
rewire=read('S6_rewires.csv')
focal=read('S5_patient_counts.csv')
assert len(rows)==3
from scipy.stats import mannwhitneyu
raw=pd.read_csv(P/'S5_chronos_examples.csv')
for key,r in rows.iterrows():
 n=nodes.loc[key]
 f=focal.loc[key]
 p=pheno.loc[key] if key in pheno.index else f
 vals=raw[raw.gene==key[1]]
 v=[vals.loc[vals.focal==b,'effect'] for b in [True,False]]
 np.testing.assert_allclose([len(a) for a in v],[r.n_ko,r.n_other])
 np.testing.assert_allclose([np.median(a) for a in v],[r.median_ko,r.median_other])
 np.testing.assert_allclose(mannwhitneyu(*v,alternative='less').pvalue,r.p,rtol=1e-8,atol=1e-13)
 for k in ['degree','degree_best','pagerank_best','relative_input_rank','idop_rank_position','ppr_rank','symmetric_rank','log_idop_rank','p_relative','received','sent','net','idop_score','hit','n_ko','n_other']:
  np.testing.assert_allclose(float(r[k]),float(n[k]),rtol=1e-8,atol=1e-11)
 for k in ['median_ko','median_other','diff','p','q','q_all']:
  if k in p:np.testing.assert_allclose(r[k],p[k],rtol=1e-8,atol=1e-13)
 np.testing.assert_allclose([r.selected_of_250_rewirings,r.rewiring_q],[rewire.loc[key,'selected'],rewire.loc[key,'q']])
 assert r['n_focal_effect_le_neg_0.5']==f.ko_at_most_minus_half
 assert r['n_other_effect_le_neg_0.5']==f.others_at_most_minus_half
print('Figure 5 case records, ranks, transfers, screens and rewiring counts verified.')

