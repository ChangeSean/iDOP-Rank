"""Audit one-way activity switches and fixed-active-set updates after S11 deletions.

Run python -B S11/check_switches.py from the extraction root to refit all
1,167 cases and verify switch_audit.csv. Add --write to regenerate that file.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
KEYS = ["study", "context", "gene", "source"]
Q = 0.1
TOL = 1e-9
sys.dont_write_bytecode = True


def read(path):
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


def audit_context(study, context, nodes, queries, g, solver):
    # Sort gene IDs once to reproduce the tie rule in the fixed candidate pool.
    t, s = g.nonzero()
    p = nodes.p_relative.to_numpy()
    orig = nodes.idop_score.to_numpy()
    pool = np.flatnonzero(nodes.low & nodes.evaluable)
    quota = (len(pool) + 9) // 10
    n = len(nodes)

    def rank(x, i):
        return int(1 + np.sum(x[pool] > x[i]) + np.sum((x[pool] == x[i]) & (pool < i)))

    paired = g[s, t].A1.astype(bool)
    active = orig[s] > orig[t]
    a = sparse.csr_matrix((np.ones(active.sum()), (s[active], t[active])), shape=g.shape)
    h = a + a.T
    lu = splu((sparse.eye(n) + Q * (sparse.diags(h.sum(1).A1) - h)).tocsc())
    r = lu.solve(p)
    initial_gap = r[s] - r[t]
    assert np.max(abs(orig - r)) < TOL
    assert np.array_equal(active, initial_gap > 0)

    # The undirected-union reference is separate from the rank-one update.
    union = g.maximum(g.T)
    lap = sparse.diags(union.sum(1).A1) - union
    rl = sparse.linalg.spsolve(sparse.eye(n, format="csc") + Q * lap.tocsc(), p)
    reversed_gaps = np.sum((rl[s] - rl[t] < -TOL) & ~paired)
    singles = np.sum(~paired)

    for row in queries.itertuples():
        j, i = nodes.index.get_indexer([row.source, row.gene])
        assert min(i, j) >= 0 and quota == row.quota and rank(r, i) == row.rank
        e = np.flatnonzero((s == j) & (t == i)).item()
        assert active[e] and abs(Q * initial_gap[e] - row.flow) < TOL
        b = np.zeros(n)
        b[j], b[i] = 1, -1
        u = lu.solve(b)
        denom = 1 - Q * (u[j] - u[i])
        assert denom > 0
        z = r + Q * (r[j] - r[i]) / denom * u
        linear_rank = rank(z, i)

        # Restore the intact graph before each deletion and solve from p.
        mod = g.copy()
        mod[i, j] = 0
        mod.eliminate_zeros()
        x = solver(mod, p)[0]
        actual = rank(x, i)
        assert abs(x[i] - row.deleted_score) < TOL
        assert actual == row.deleted_rank and (actual > quota) == row.out

        # Count only switches on surviving arrows. Paired arrows contribute
        # one symmetric quadratic term, so exclude them from one-way counts.
        gap = x[s] - x[t]
        switch = active != (gap > 0)
        switch[e] = False
        single = switch & ~paired
        clear = single & (abs(initial_gap) > TOL) & (abs(gap) > TOL)
        turned_on = clear & (gap > 0)
        new_inputs = sorted(nodes.index[s[turned_on & (t == i)]].tolist())
        yield dict(
            gene_id=row.gene, source_id=row.source, quota=quota, original_rank=row.rank,
            study=study, ctx=context, gene=row.symbol, j=row.source_symbol,
            n=row.n_positive, paired=paired[e], f=row.flow, change=switch.any(),
            unidir=single.any(), clear=clear.any(), nclear=clear.sum(),
            on=turned_on.sum(), off=(clear & (gap < 0)).sum(), sm=linear_rank,
            rank=actual, exit=row.out, rankmiss=linear_rank != actual,
            exitmiss=(linear_rank > quota) != row.out, targeterr=abs(z[i] - x[i]),
            maxerr=abs(x - z).max(), local=row.local, rl=rank(rl, i),
            rld=Q * (rl[j] - rl[i]), rlrev=reversed_gaps, rlsingle=singles,
            activated_inputs="|".join(new_inputs)
        )


def verify(data):
    assert len(data) == 1167 and data.groupby(["study", "ctx"]).ngroups == 19
    assert (data.on + data.off == data.nclear).all()
    assert data.groupby("study").clear.sum().to_dict() == {"Natural isolates": 16, "ProCan": 448}
    assert data.clear.sum() == 464 and data.rankmiss.sum() == 30 and data.exitmiss.sum() == 2
    assert not (data.rankmiss & ~data.clear).any()
    assert data.local.sum() == 979 and (~data.exit).sum() == 994
    assert (data.local & data.clear).sum() == 338
    assert not (data.local & data.exit).any()
    errors = data.loc[data.exitmiss]
    assert not errors.local.any() and not errors.exit.any()
    assert (errors.quota == 93).all() and (errors.sm == 94).all() and (errors["rank"] == 93).all()
    assert set(zip(errors.ctx, errors.j, errors.gene, errors.original_rank, errors.activated_inputs)) == {
        ("Breast", "GGCT", "NAPG", 80, "NAPA"),
        ("CNS/Brain", "VIM", "SET", 75, "ATP6AP1|BPNT1")
    }
    print(data.groupby("study")[["clear", "rankmiss", "exitmiss", "local"]].sum())
    print("One-way switches in 464/1167 deletions, including 338 certified retentions.")
    print("30 rank differences and 2 membership differences. No false retention certificates.")
    print(errors[["ctx", "j", "gene", "original_rank", "sm", "rank", "activated_inputs"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="S2-S6 directory containing S2 tables and ranking.py")
    parser.add_argument("--write", action="store_true", help="Regenerate switch_audit.csv after checks")
    args = parser.parse_args()
    source = args.source or next((d for d in [HERE.parent / "S2-S6", HERE.parent / "Tables/S2-S6"]
                                  if (d / "S2_nodes.csv").is_file()), None)
    if source is None or not (source / "ranking.py").is_file():
        parser.error("Specify --source PATH_TO_S2-S6 containing the original ranking.py.")
    sys.path.insert(0, str(source.resolve()))
    from ranking import graph, idop_rank

    all_nodes = read(source / "S2_nodes.csv")
    ref = read(HERE / "S11_edges.csv")
    local = read(HERE / "S11_local.csv")
    queries = ref.merge(local[KEYS + ["local"]], on=KEYS, validate="one_to_one")
    assert len(queries) == len(ref) == len(local) == 1167
    edges = {study: read(source / f"S2_edges_{kind}.csv")
             for study, kind in [("Natural isolates", "yeast"), ("ProCan", "human")]}
    records = []
    with threadpool_limits(limits=1):
        for (study, ctx), part in queries.groupby(["study", "context"]):
            nodes = all_nodes[(all_nodes.study == study) & (all_nodes.context == ctx)]
            nodes = nodes.set_index("gene").sort_index()
            g = graph(nodes.index, edges[study])
            records.extend(audit_context(study, ctx, nodes, part, g, idop_rank))
    result = pd.DataFrame(records)
    verify(result)
    path = HERE / "switch_audit.csv"
    if args.write:
        result.to_csv(path, index=False, lineterminator="\n")
    saved = read(path)
    saved["activated_inputs"] = saved.activated_inputs.fillna("")
    pd.testing.assert_frame_equal(saved, result, check_exact=False, rtol=0, atol=1e-9)
    print(f"Verified all {len(result)} rows of {path.name}.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks.")
    main()
