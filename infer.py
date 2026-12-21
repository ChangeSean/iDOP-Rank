"""Infer a binary iDOP graph from one cross-sectional abundance matrix."""
import argparse
import csv
import gzip
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, OptimizeWarning
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from threadpoolctl import threadpool_limits


def load(path):
    opener = gzip.open if path.suffix.lower() == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        records = list(reader)
    genes = header[1:]
    if len(genes) < 2 or len(records) < 2:
        raise ValueError('Provide at least two samples and two measured proteins.')
    if any(len(row) != len(header) for row in records):
        raise ValueError('All rows must have the same number of fields as the header.')
    samples = [r[0] for r in records]
    for ids in (samples, genes):
        if len(set(ids)) != len(ids) or any(not i.strip() for i in ids):
            raise ValueError('Use unique, nonempty sample and protein identifiers.')
    x = np.array([r[1:] for r in records], dtype=float, order='F')
    if not np.isfinite(x).all() or np.min(x) <= 0:
        raise ValueError('Supply finite, strictly positive values after missing-value handling.')
    if (np.ptp(x, axis=0) == 0).any():
        raise ValueError('Remove constant columns and their matching prior rows.')
    return np.array(genes), np.array(samples), x


def infer(genes, x, out):
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=0)
    n = len(genes)
    indices = np.arange(n)
    incoming = np.zeros(n, dtype=int)
    outgoing = np.zeros(n, dtype=int)
    with (out/'edges.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source', 'target'])
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            for target in indices:
                others = indices[indices != target]
                model = Lasso(alpha=0.1, fit_intercept=True, selection='cyclic',
                              tol=1e-5, max_iter=100000, copy_X=False)
                model.fit(z[:, others], z[:, target])
                sources = others[model.coef_ != 0]
                incoming[target] = len(sources)
                outgoing[sources] += 1
                writer.writerows((genes[s], genes[target]) for s in sources)
    degree = incoming + outgoing
    pd.DataFrame(dict(gene=genes, indegree=incoming, outdegree=outgoing,
                      degree=degree, low=degree <= np.median(degree))).to_csv(out/'nodes.csv', index=False)
    print(f'{len(x)} samples, {n} proteins, {incoming.sum()} edges, median total degree {np.median(degree):g}')


def power(genes, samples, x, out):
    """Descriptive nonlinear least squares on a rescaled relative-total axis."""
    total = x.sum(axis=1)
    order = np.argsort(total, kind='stable')
    q = np.log1p(total[order])
    keep = np.arange(len(q)) >= int(.01 * len(q))
    pd.DataFrame(dict(sample=samples[order], total=total[order], q=q,
                      in_fit=keep)).to_csv(out/'quasi_axis.csv', index=False)
    q = q[keep]
    if len(q) < 3 or np.ptp(q) <= 1e-9 * max(1., abs(q.mean())):
        raise ValueError('Power diagnostics need a varying axis and at least three retained samples.')
    pivot = np.exp(np.mean(np.log(q)))
    def model(t, a, b):
        return a * t**b
    rows = []
    for gene, y in zip(genes, x[order[keep]].T):
        if np.ptp(y) == 0:
            rows.append((gene, pivot, y[0], 0., np.nan))
            continue
        unit = y.mean()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', OptimizeWarning)
            (a, b), _ = curve_fit(model, q/pivot, y/unit, p0=(1., 0.),
                                  maxfev=30000, ftol=1e-12, xtol=1e-12)
        fitted = model(q/pivot, a*unit, b)
        r2 = 1 - np.sum((y-fitted)**2)/np.sum((y-y.mean())**2)
        rows.append((gene, pivot, a*unit, b, r2))
    fits = pd.DataFrame(rows, columns=['gene','q_ref','amplitude_at_q_ref','b','r2'])
    fits.to_csv(out/'power_fits.csv', index=False)
    print(f'Median in-sample power-law R2 {fits.r2.median():.6g}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix', required=True, type=Path, help='Sample IDs in column 1, protein IDs across the header.')
    p.add_argument('--out', type=Path, required=True, help='Output directory.')
    p.add_argument('--power', action='store_true', help='Also fit the descriptive power curves.')
    args = p.parse_args()
    genes, samples, x = load(args.matrix)
    args.out.mkdir(parents=True, exist_ok=True)
    infer(genes, x, args.out)
    if args.power:
        power(genes, samples, x, args.out)
