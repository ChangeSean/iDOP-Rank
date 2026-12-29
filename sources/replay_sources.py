"""Optional offline reconstruction of node inputs and screening tests from the published sources."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from check_inputs import HERE, INDEX, check_s2, require, test_table


def files(folder, frozen):
    manifest = pd.read_csv(HERE / 'Source_manifest.csv', encoding='utf-8-sig')
    paths = {}
    for row in manifest.itertuples():
        if frozen and row.Analysis in ['Human gene annotation', 'Yeast annotation']:
            continue
        path = folder / row.Local_filename
        digest = sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        require(digest.hexdigest() == row.SHA256_local_copy, f'Snapshot mismatch for {path.name}')
        paths[row.Analysis] = path
    return paths


def check_inputs(frame, reference):
    fields = ['n_a', 'n_b', 'mean_a', 'mean_b', 'p_relative']
    frame = frame.sort_index()
    require(frame.index.equals(reference.index), 'Node index')
    np.testing.assert_allclose(frame[fields], reference[fields], rtol=1e-8, atol=1e-11)


def yeast(fileset, nodes):
    def sheet(name, header):
        return pd.read_excel(fileset['Yeast proteome'], sheet_name=f'SI Table {name}',
                             header=header - 1, keep_default_na=False, na_values=['NA'])
    raw = sheet(3, 4).set_index('Protein').astype(float)
    info = sheet(1, 5).set_index('Standardized_name')
    panel = sheet(7, 5).set_index('Standardized_name')
    require(raw.shape == (1576, 796) and len(panel) == 613, 'Yeast panel')
    require(set(raw.index) == set(nodes.index), 'ORF coverage')
    if 'Yeast annotation' in fileset:
        sgd = pd.read_csv(fileset['Yeast annotation'], sep='\t', header=None,
                          usecols=[0, 1, 3, 8], keep_default_na=False)
        anno = sgd.loc[(sgd[1] == 'ORF') & sgd[3].isin(raw.index)].set_index(3).loc[raw.index]
        require(anno.index.is_unique and anno[0].is_unique, 'SGD mapping')
        require(all(int(c) == ord(g[1]) - 64 for g, c in anno[8].items()), 'SGD chromosome')
    # Use only observed values in the contrast, without imputing abundance.
    meta = info.loc[panel.index]
    strata = pd.factorize(meta.Clades.astype(str) + ' / ' + meta.Ploidy.astype(str))[0]
    valid = ~meta.Clades.isin(['', 'NA', 'unknown']).to_numpy() & meta.Clades.notna().to_numpy()
    group = panel.Aneuploidies.ne('euploid').to_numpy()
    eligible = {i: valid & ~panel.Aneuploidies.str.contains(f'*{i};', regex=False).to_numpy()
                for i in range(1, 17)}
    rows = []
    used = np.zeros(len(meta), dtype=bool)
    for gene, y in raw[panel.index].iterrows():
        y = y.to_numpy()
        ok = eligible[ord(gene[1]) - 64] & np.isfinite(y)
        a, b = ok & group, ok & ~group

        def sums(mask, weights=None):
            return np.bincount(strata[mask], weights=weights, minlength=strata.max()+1)

        na, nb = sums(a), sums(b)
        keep = (na > 0) & (nb > 0)
        used |= ok & keep[strata]
        na, nb = na[keep], nb[keep]
        w = na * nb / (na + nb)
        w /= w.sum()
        ma = w @ (sums(a, y[a])[keep] / na)
        mb = w @ (sums(b, y[b])[keep] / nb)
        rows.append([gene, na.sum(), nb.sum(), ma, mb, abs(ma - mb) / mb])
    require(used.sum() == 475, 'Contributing strains')
    check_inputs(pd.DataFrame(rows, columns=['gene','n_a','n_b','mean_a','mean_b','p_relative'])
                 .set_index('gene'), nodes)

    assays = pd.read_excel(fileset['Yeast deletions'], sheet_name='Sheet1')
    assays['orf'] = assays['Array ORF'].str.upper()
    rep = assays[['Score 1', 'Score 2', 'Score 3']]
    dis = assays['Disomic chromosome']
    chrom = assays.orf.str.extract(r'^Y([A-P])[LR]\d{3}[WC](?:-[A-Z]+)?$', expand=False)
    chrom = chrom.map({chr(64+i): i for i in range(1,17)})
    valid = dis.isin([1,5,9,12,16]) & chrom.notna() & dis.ne(chrom) & rep.count(axis=1).ge(2)
    assays['negative'] = rep.lt(0).sum(axis=1).ge(2) & assays['Avg score'].lt(-0.1)
    summary = assays.loc[valid].groupby('orf').negative.agg(['size', 'sum'])
    scored = nodes.join(summary, on=nodes.index.str.upper())
    require((scored.evaluable == scored['size'].ge(4)).all(), 'Disome coverage')
    eligible = scored.loc[scored.evaluable]
    require((eligible.hit == eligible['sum'].ge(3)).all(), 'Disome phenotype')
    print('Yeast inputs and disome labels verified.', flush=True)


def map_genes(columns, fileset):
    frozen = pd.read_csv(HERE / 'ProCan_mapping.csv.gz', dtype=str, keep_default_na=False)
    if 'Human gene annotation' in fileset:
        h = pd.read_csv(fileset['Human gene annotation'], sep='\t', dtype=str,
                        usecols=['symbol', 'uniprot_ids', 'entrez_id', 'status'])
        h = h.loc[h.status.eq('Approved')].dropna()
        h['accession'] = h.uniprot_ids.str.split('|', regex=False)
        h = h.explode('accession')
        h = h.loc[~h.accession.duplicated(keep=False)].set_index('accession')
        a = pd.DataFrame({'input': columns, 'accession': columns.str.split(';').str[0]})
        a = a.join(h, on='accession')
        keep = (a.symbol.notna() & ~a.symbol.duplicated(keep=False)
                & ~a.entrez_id.duplicated(keep=False))
        chosen = a.loc[keep, frozen.columns].sort_values('input').reset_index(drop=True)
        pd.testing.assert_frame_equal(chosen, frozen, check_dtype=False)
    return frozen.set_index('input')


def procan(fileset, nodes, tests):
    # Match by model identifiers. All subject-level data remain in memory.
    models = pd.read_csv(fileset['Model metadata'], low_memory=False)
    sample = pd.read_excel(fileset['ProCan metadata'], sheet_name='Cell line level sample info',
                           header=1)
    matrix = pd.read_excel(fileset['ProCan proteome'], sheet_name='Prot matrix excl single-peptide',
                           header=1, index_col='Project_Identifier').astype(float)
    require(set(sample.Project_Identifier) == set(matrix.index), 'Cell line keys')
    linked = (models.ModelID.isin(sample.BROAD_ID.dropna().str.split(';').explode())
              | models.SangerModelID.isin(sample.model_id)
              | models.CCLEName.isin(sample.CCLE_ID.dropna().str.split(';').explode()))
    base = models.dropna(subset=['PatientID','OncotreeLineage','OncotreePrimaryDisease'])
    base = base.loc[~base.OncotreeLineage.isin(['Other','Fibroblast'])
                    & ~base.OncotreePrimaryDisease.isin(['Non-Cancerous','Hereditary Spherocytosis'])]
    base = base.loc[base.groupby('PatientID').OncotreeLineage.transform('nunique').eq(1)]
    meta = sample.merge(base[['PatientID','ModelID','OncotreeLineage','SangerModelID']],
                        left_on='model_id', right_on='SangerModelID', how='inner')
    duplicate = models.SangerModelID[models.SangerModelID.duplicated(keep=False)]
    meta = meta.loc[~meta.model_id.isin(duplicate) &
                    (meta.BROAD_ID.isna() | meta.BROAD_ID.eq(meta.ModelID))]
    meta = meta.set_index('Project_Identifier')
    x = matrix.loc[meta.index].groupby(meta.PatientID).median()
    groups = meta.groupby('PatientID').OncotreeLineage.first().reindex(x.index)
    mapping = map_genes(x.columns, fileset)
    x = x.loc[:, mapping.index].rename(columns=mapping.symbol.to_dict())
    x = x.loc[:, x.notna().mean().ge(0.9) & x.std().gt(0)].sort_index(axis=1)
    require(x.shape == (933, 1822), 'Protein panel')
    abundance = np.exp2(x)
    print('ProCan identifiers and protein panel verified.', flush=True)

    effect = fileset['Gene effect']
    headers = pd.read_csv(effect, nrows=0).columns
    ids = pd.read_csv(effect, usecols=[headers[0]]).iloc[:, 0]
    ko = base.loc[~base.PatientID.isin(models.loc[linked, 'PatientID'])
                  & base.ModelID.isin(ids)].set_index('ModelID')
    require(len(ko) == 509 and ko.PatientID.nunique() == 499, 'Screen panel')
    require(set(x.index).isdisjoint(ko.PatientID), 'Patient overlap')
    named = mapping.loc[mapping.symbol.isin(x.columns)].set_index('entrez_id').symbol
    cols = pd.Series(headers[1:], index=headers[1:].str.extract(r'\((\d+)\)$', expand=False))
    cols = cols[~cols.index.duplicated(keep=False) & cols.index.isin(named.index)]
    matrix = pd.read_csv(effect, index_col=0, usecols=[headers[0], *cols]).loc[ko.index]
    matrix.columns = [named.loc[i] for i in cols.index]
    effects = matrix.groupby(ko.PatientID).median()
    labels = ko.groupby('PatientID').OncotreeLineage.first().reindex(effects.index)
    counts = pd.concat([groups.value_counts(), labels.value_counts()], axis=1).fillna(0)
    focus = counts.loc[(counts >= 10).all(axis=1) & ((counts.sum() - counts) >= 50).all(axis=1)]
    require(set(focus.index) == set(tests.index.get_level_values('lineage')), 'Lineage coverage')
    rows, screen = [], []
    for c in focus.index:
        a, b = abundance.loc[groups == c], abundance.loc[groups != c]
        ma, mb = a.mean(), b.mean()
        rows.append(pd.DataFrame(dict(lineage=c, gene=x.columns, n_a=a.count(), n_b=b.count(),
                                      mean_a=ma, mean_b=mb, p_relative=(ma-mb).abs()/mb)))
        a, b = effects.loc[labels == c], effects.loc[labels != c]
        keep = a.count().ge(10) & b.count().ge(50)
        a, b = a.loc[:,keep], b.loc[:,keep]
        p = mannwhitneyu(a, b, axis=0, alternative='less', nan_policy='omit',
                        method='asymptotic').pvalue
        screen.append(pd.DataFrame(dict(lineage=c, gene=a.columns, n_focal=a.count(),
                                        n_other=b.count(), median_focal=a.median(),
                                        median_other=b.median(), P_raw=p)))
    check_inputs(pd.concat(rows).set_index(INDEX), nodes)
    result = pd.concat(screen).set_index(INDEX).sort_index()
    require(result.index.equals(tests.index), 'Screen keys')
    np.testing.assert_allclose(result, tests[result.columns], rtol=3e-10, atol=1e-13)
    print('ProCan abundance contrasts and all 32,022 raw screening tests verified.')


def replay(source, folder):
    t = test_table()
    check_s2(t, folder)
    nodes = pd.read_csv(folder / 'S2_nodes.csv', float_precision='round_trip')
    y = nodes.loc[nodes.study.eq('Natural isolates')].set_index('gene').sort_index()
    h = nodes.loc[nodes.study.eq('ProCan')].rename(columns={'context': 'lineage'})
    yeast(source, y)
    procan(source, h.set_index(INDEX).sort_index(), t)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True, help='Directory of named inputs from Source_manifest.csv')
    parser.add_argument('--s2', type=Path, required=True, help='Directory containing S2_nodes.csv and S2_phenotypes.csv')
    parser.add_argument('--frozen-mapping', action='store_true',
                        help='Use the saved crosswalk and skip the two rolling annotation downloads')
    args = parser.parse_args()
    replay(files(args.raw, args.frozen_mapping), args.s2)
