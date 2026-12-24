"""Verify the main table by network, input, scoring method and node ID."""
from pathlib import Path
import csv,sys
import pandas as pd
import numpy as np
p=Path(__file__).resolve().parent
d=np.load(p.parent/'S8'/'S8_test.npz')
s=pd.read_csv(p/'S1_networks.csv',keep_default_na=False)
np.testing.assert_array_equal(d['seed'],s.seed)
outside=np.zeros_like(d['truth'],dtype=bool)
for i,items in enumerate(s.inferred_outside_both):
 for node in items.split('|'):
  if node:outside[i,int(node[1:])]=True
rows=[]
for lab,method in [('iDOP-Rank','idop'),('Input alone','zero'),('Personalized PageRank','ppr'),('Regularized Laplacian','undirected')]:
 for idx in ['rel_control','delta_log','cohen_log']:
  ii=list(d['names']).index(idx); mm=list(d['methods']).index(method)
  ids=d['picks'][:,0,ii,mm,:].astype(int)
  assert np.all(ids[:,0]!=ids[:,1])
  hit=np.take_along_axis(d['truth'],ids,axis=1)
  out=np.take_along_axis(outside,ids,axis=1)
  np.testing.assert_array_equal(hit.sum(1),d['hits'][:,0,ii,mm])
  rows.append(dict(method=lab,initial=idx,networks=len(ids),slots=ids.size,low_hits=int(hit.sum()),outside_both_hits=int((hit&out).sum())))
r=pd.DataFrame(rows)
file=p/'S1_table1.csv'
if '--write' in sys.argv:r.to_csv(file,index=False)
pd.testing.assert_frame_equal(r,pd.read_csv(file))
print(r.to_string(index=False))
