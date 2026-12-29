"""Verify all 32,022 lineage tests, correction families and S2 screening flags."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

HERE = Path(__file__).resolve().parent
INDEX = ['lineage', 'gene']
BH = 'P_adjusted_BH_within_lineage'
TABLE = 'ProCan_32022_tests.csv.gz'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def test_table():
    df = pd.read_csv(HERE / TABLE, float_precision='round_trip')
    require(not df.isna().any().any(), 'Incomplete test table')
    require(len(df) == 32022 and not df.duplicated(INDEX).any(), 'Test keys')
    require(df['screen_hit'].dtype == bool and df['low_degree'].dtype == bool, 'Flags')
    require(df.lineage.nunique() == 18 and df.gene.nunique() == 1779, 'Families')
    require(df.groupby('lineage').size().eq(1779).all(), 'Family sizes')
    require((df.n_focal.ge(10) & df.n_other.ge(50)).all(), 'Minimum coverage')
    np.testing.assert_allclose(df.focal_minus_other, df.median_focal - df.median_other,
                               rtol=1e-12, atol=1e-14)
    for _, g in df.groupby('lineage'):
        # The family includes evaluable genes of all degrees.
        adjusted = false_discovery_control(g.P_raw.to_numpy(), method='bh')
        np.testing.assert_allclose(g[BH], adjusted, rtol=1e-12, atol=1e-14)
    hits = df.median_focal.le(-0.5) & df.focal_minus_other.le(-0.2) & df[BH].lt(0.05)
    require(hits.equals(df.screen_hit), 'Threshold mismatch')
    require(hits.sum() == 185 and (hits & df.low_degree).sum() == 83, 'Hit counts')
    print('18 families of 1,779 tests verified. 185 hits, 83 at low degree.')
    return df.set_index(INDEX).sort_index()


def check_s2(t, folder):
    def load(name):
        r = pd.read_csv(folder / name, float_precision='round_trip')
        result = (r.loc[r.study.eq('ProCan')].rename(columns={'context': 'lineage'})
                  .set_index(INDEX).sort_index())
        require(result.index.is_unique, 'Duplicate S2 keys')
        return result
    nodes = load('S2_nodes.csv')
    s = nodes.loc[nodes.evaluable]
    require(s.index.equals(t.index), 'S2 evaluable keys')
    require((s.hit == t.screen_hit).all() and (s.low == t.low_degree).all(), 'S2 flags')
    require((s.n_ko == t.n_focal).all() and (s.n_other == t.n_other).all(), 'S2 counts')
    ph = load('S2_phenotypes.csv')
    obs = t.loc[t.screen_hit & t.low_degree]
    require(obs.index.equals(ph.index), 'S2 phenotype subset')
    for col, ref in [('median_focal', 'median_ko'), ('median_other', 'median_other'),
                     ('focal_minus_other', 'diff'), ('P_raw', 'p'), (BH, 'q'),
                     ('n_focal', 'n_ko'), ('n_other', 'n_other')]:
        np.testing.assert_allclose(obs[col], ph[ref], rtol=3e-8, atol=1e-13)
    entrants = s.low & s.relative_input_rank.gt(93) & s.idop_rank_position.le(93)
    require(entrants.sum() == 242 and t.index[entrants & t.screen_hit].tolist()
            == [('Head and Neck', 'CRKL')], 'Entrant cross-check')
    print('S2 counts, screening flags, low-degree phenotypes and 242 entrants verified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--s2', type=Path, help='Folder containing S2_nodes.csv and S2_phenotypes.csv')
    args = parser.parse_args()
    tests = test_table()
    if args.s2 is not None:
        check_s2(tests, args.s2)
