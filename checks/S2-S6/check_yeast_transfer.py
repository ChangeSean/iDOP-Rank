"""Verify Table S5_yeast_transfer.csv using S2_nodes.csv and S5_disomes.csv."""
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent
nodes = pd.read_csv(P/'S2_nodes.csv', float_precision='round_trip')
scores = pd.read_csv(P/'S5_disomes.csv')
table = pd.read_csv(P/'S5_yeast_transfer.csv').set_index('gene')
candidates = nodes.query("context == 'Disomes' and low == True and evaluable == True").set_index('gene')
assert len(candidates) == 461
k = int(np.ceil(.1*len(candidates)))
initial = set(candidates.nlargest(k, 'p_relative', keep='all').index)
final = set(candidates.nlargest(k, 'idop_score', keep='all').index)
assert k == len(initial) == len(final) == 47
assert len(table) == 53 and set(table.index) == initial | final
assert set(table.query("transfer_status == 'entered'").index) == final - initial
assert set(table.query("transfer_status == 'retained'").index) == initial & final
assert set(table.query("transfer_status == 'exited'").index) == initial - final
for col in table.columns.difference(['transfer_status']):
    expected = candidates.loc[table.index, col]
    if col in ['symbol', 'hit']:
        assert (table[col] == expected).all(), col
    else:
        np.testing.assert_allclose(table[col],expected,atol=5e-12,rtol=1e-10,err_msg=col)
entrants = table.query("transfer_status == 'entered'")
assert len(entrants) == 6
assert entrants[['degree_best','pagerank_best']].min().min() > k
assert entrants.net.max() < 0
d = scores[scores.gene.isin(entrants.index)]
assert len(d) == 30 and d.groupby('gene').disome.nunique().eq(5).all()
assert not d.negative.any()
print("S5 yeast transfer verified. 41 retained, six entered, six exited. All 30 entrant assays checked.")
