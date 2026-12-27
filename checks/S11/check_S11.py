"""Replay the original S2-S6 solver for all entrants, with and without incoming arrows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ["study", "context", "gene"]
TOL = 1e-10
eq = np.testing.assert_array_equal


def locate(folder):
    candidates = [folder] if folder else [HERE.parent / "S2-S6", HERE.parent / "Tables/S2-S6"]
    for path in candidates:
        if (path / "S2_nodes.csv").is_file() and (path / "ranking.py").is_file():
            return path.resolve()
    raise FileNotFoundError("Supply the S2-S6 directory with --source or extract it alongside S11.")


def read(folder, name):
    return pd.read_csv(folder / (name + ".csv"), low_memory=False, float_precision="round_trip")


def close(a, b):
    np.testing.assert_allclose(a, b, atol=TOL, rtol=1e-10)


def solve_context(job):
    folder, study, context, nodes, fixed, rewires = job
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    from ranking import graph, idop_rank

    q = nodes.set_index("gene").sort_index()
    label = q.index.to_numpy()
    symbol = q.symbol.to_numpy()
    kind = "yeast" if study == "Natural isolates" else "human"
    g = graph(q.index, read(folder, "S2_edges_" + kind))
    degree = g.getnnz(axis=0) + g.getnnz(axis=1)
    eq(degree, q.degree)
    eq(degree <= np.median(degree), q.low)
    pool = np.flatnonzero(q.low & q.evaluable)
    k = (len(pool) + 9) // 10
    p = q.p_relative.to_numpy()
    close(p, abs(q.mean_a - q.mean_b) / q.mean_b)
    # Ranks are one-based within the original eligible pool only.
    def ranks(v):
        r = np.zeros(len(v), int)
        r[pool[np.argsort(-v[pool], kind="stable")]] = np.arange(1, len(pool) + 1)
        return r

    diagnostics = []
    def solve(matrix):
        x, incoming, outgoing = idop_rank(matrix, p, strength=0.1)
        err = max(abs(x - (p + incoming - outgoing)))
        mass = abs(x.sum() - p.sum())
        flow = abs(incoming.sum() - outgoing.sum())
        close(x, p + incoming - outgoing)
        close(x.sum(), p.sum())
        close(incoming.sum(), outgoing.sum())
        diagnostics.append((err, mass, flow))
        return x, incoming, outgoing, ranks(x)

    score, received, sent, rank = solve(g)
    for observed, col in [(score, "idop_score"), (received, "received"),
                          (sent, "sent"), (received - sent, "net")]:
        close(observed, q[col])
    input_rank = ranks(p)
    eq(input_rank[pool], q.relative_input_rank.iloc[pool])
    eq(rank[pool], q.idop_rank_position.iloc[pool])
    entrants = pool[(rank[pool] <= k) & (input_rank[pool] > k)]
    entrants = entrants[np.argsort(rank[entrants])]
    fixed = fixed[fixed.status == "entered"].set_index("gene").sort_index()
    eq(sorted(label[entrants]), fixed.index)
    eq(fixed.quota, k)
    re = rewires.set_index("gene").loc[label[pool]]
    eq(re.new_rank.to_numpy(), rank[pool])
    eq(re.quota, k)
    close(re.p, (re.at_least_as_high + 1) / 251)
    t, s = g.nonzero()
    flow = 0.1 * np.maximum(score[s] - score[t], 0.)
    close(np.bincount(t, weights=flow, minlength=len(q)), received)
    close(np.bincount(s, weights=flow, minlength=len(q)), sent)
    base = dict(study=study, context=context)
    details, edges = [], []
    for i in entrants:
        gene = label[i]
        row = q.iloc[i]
        ref = re.loc[gene]
        start, stop = g.indptr[i:i+2]
        positions = np.arange(start, stop)
        active = [pos for pos in positions if flow[pos] > 0]
        active.sort(key=lambda pos: (-flow[pos], label[s[pos]]))
        close(sum(flow[pos] for pos in active), received[i])
        eq(g.indices[positions], s[positions])
        eq(fixed.at[gene, "gain"], input_rank[i] - rank[i])
        eq(fixed.at[gene, "hit"], row.hit)
        eq(fixed.at[gene, "symbol"], symbol[i])

        def delete(where):
            edited = g.copy()
            edited.data[where] = 0.
            edited.eliminate_zeros()
            eq(edited.nnz, g.nnz - len(where))
            xx, ii, oo, rr = solve(edited)
            return xx[i], rr[i], ii[i], oo[i]

        single = []
        for j, pos in enumerate(active, 1):
            u = s[pos]
            after, r, inc, outflow = delete([pos])
            drop = score[i] - after
            single.append(dict(source=label[u], source_symbol=symbol[u], source_score=score[u],
                flow=flow[pos], share=flow[pos]/received[i], flow_rank=j, deleted_score=after,
                deleted_rank=r, deleted_received=inc, deleted_sent=outflow, score_drop=drop,
                rank_loss=r-rank[i], drop_minus_flow=drop-flow[pos], drop_over_flow=drop/flow[pos],
                out=r > k))
        all_score, all_rank, all_received, all_sent = delete(positions)
        close(all_received, 0.)
        if single:
            # The first individual refit is exactly the top-source deletion.
            top = single[0]
            max_drop = max(z["score_drop"] for z in single)
            for z in single:
                z["is_max_drop"] = max_drop - z["score_drop"] <= TOL
            best = next(z for z in single if z["is_max_drop"])
        else:
            close(all_score, score[i])
            eq(all_rank, rank[i])
            all_score, all_rank, all_sent = score[i], rank[i], sent[i]
            max_drop = 0.
            top = dict(source="", source_symbol="", flow=0., share=np.nan, deleted_score=score[i],
                       deleted_rank=rank[i], score_drop=0., out=False, is_max_drop=np.nan)
            best = top
        detail = dict(**base, gene=gene, symbol=symbol[i], quota=k, hit=row.hit, degree=degree[i],
            degree_best=int(row.degree_best), pagerank_best=int(row.pagerank_best),
            outside_both=bool(row.degree_best > k and row.pagerank_best > k),
            input_rank=input_rank[i], rank=rank[i], gain=input_rank[i]-rank[i], input=p[i],
            score=score[i], received=received[i], sent=sent[i], net=received[i]-sent[i],
            n_incoming=len(positions), n_positive=len(single), top_source=top["source"],
            top_symbol=top["source_symbol"], top_flow=top["flow"], top_share=top["share"],
            top_score=top["deleted_score"], top_rank=top["deleted_rank"],
            top_drop=top["score_drop"], top_out=top["out"], all_score=all_score, all_rank=all_rank,
            all_drop=score[i]-all_score, all_out=all_rank > k, all_sent=all_sent, max_drop=max_drop,
            max_drop_source=best["source"], max_drop_symbol=best["source_symbol"],
            top_is_max=top["is_max_drop"], any_single_out=any(z["out"] for z in single),
            n_single_out=sum(z["out"] for z in single), rewire_selected=int(ref.selected),
            rewire_frequency=ref.selected/250, rewire_median_rank=ref.median_rank,
            rewire_p=ref.p, rewire_q=ref.q, passed=int(fixed.at[gene, "passed"]),
            passed_by=int(fixed.at[gene, "passed_by"]))
        details.append(detail)
        edges.extend({**detail, **z} for z in single)
    errors = np.asarray(diagnostics)
    audit = dict(**base, nodes=len(q), arrows=g.nnz, pool=len(pool), quota=k, entrants=len(details),
        positive_edges=len(edges), solves=len(errors), input_sum=p.sum(), score_sum=score.sum(),
        received_sum=received.sum(), sent_sum=sent.sum(), baseline_max_balance_error=errors[0,0],
        max_score_error_vs_S2=max(abs(score-q.idop_score)), max_balance_error=errors[:,0].max(),
        max_mass_error=errors[:,1].max(), max_flow_error=errors[:,2].max())
    eq(audit["solves"], 1 + len(edges) + len(details))
    return details, edges, audit


def summarize(a, b):
    rows = []
    for study, group in [("Combined", a), *a.groupby("study")]:
        edges = b if study == "Combined" else b[b.study == study]
        pos = group[group.n_positive > 0]
        multi = pos[pos.n_positive > 1]
        rows.append(dict(study=study, contexts=group.context.nunique(), entrants=len(group),
            screen_hits=group.hit.sum(), outside_both=group.outside_both.sum(),
            net_positive=group.net.gt(0).sum(), net_negative=group.net.lt(0).sum(),
            net_zero=group.net.eq(0).sum(), no_inflow=group.n_positive.eq(0).sum(),
            with_inflow=len(pos), multi_inflow=len(multi), positive_edges=len(edges),
            top_is_max=int(pos.top_is_max.eq(True).sum()),
            multi_top_is_max=int(multi.top_is_max.eq(True).sum()),
            top_out=group.top_out.sum(), any_single_out=group.any_single_out.sum(),
            all_out=group.all_out.sum(), all_only_out=(group.all_out & ~group.any_single_out).sum(),
            edge_out=edges.out.sum(),
            single_drop_positive=edges.score_drop.gt(0).sum(),
            single_drop_lt_flow=edges.drop_minus_flow.lt(0).sum(),
            median_top_share=pos.top_share.median(), median_top_drop=pos.top_drop.median(),
            median_all_drop=pos.all_drop.median(), median_drop_over_flow=edges.drop_over_flow.median(),
            q25_drop_over_flow=edges.drop_over_flow.quantile(.25),
            q75_drop_over_flow=edges.drop_over_flow.quantile(.75),
            median_drop_minus_flow=edges.drop_minus_flow.median(),
            median_rewire_frequency=group.rewire_frequency.median()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Path to the original S2-S6 directory")
    parser.add_argument("--workers", type=int, default=4, help="Parallel context workers")
    parser.add_argument("--write", action="store_true", help="Regenerate the four S11 CSV files")
    args = parser.parse_args()
    folder = locate(args.source)
    nodes = read(folder, "S2_nodes")
    fixed = read(folder, "S5_fixed_input")
    rewires = read(folder, "S6_rewires")
    for t in (nodes, fixed, rewires):
        eq(t.duplicated(KEY).sum(), 0)
    f = fixed.groupby(KEY[:2])
    r = rewires.groupby(KEY[:2])
    jobs = [(folder, *key, df, f.get_group(key), r.get_group(key))
            for key, df in nodes.groupby(KEY[:2])]
    if args.workers == 1:
        results = list(map(solve_context, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(solve_context, jobs))
    a = pd.DataFrame([row for rows, _, _ in results for row in rows])
    b = pd.DataFrame([row for _, rows, _ in results for row in rows])
    audit = pd.DataFrame([diag for _, _, diag in results])
    eq((len(a), len(audit), audit.nodes.sum(), audit.pool.sum()), (248, 19, 34372, 17147))
    eq(a.n_positive.sum(), len(b))
    eq(a.gain, a.passed - a.passed_by)
    # Match archived S5 incoming transfers and any overlapping single-edge refits.
    transfers = read(folder, "S5_transfers")
    incoming = transfers[transfers.side.eq("received")].merge(a[KEY], on=KEY, validate="m:1")
    incoming = incoming.set_index(KEY + ["source"]).sort_index()
    edges = b.set_index(KEY + ["source"]).sort_index()
    eq(incoming.index.to_list(), edges.index.to_list())
    close(incoming.flow, edges.flow)
    prior = read(folder, "S5_edge_removal")
    prior = prior[prior.removed_count.eq(1)].merge(a[KEY], on=KEY, validate="m:1")
    for row in prior.itertuples():
        e = edges.loc[(row.study, row.context, row.gene, row.removed_sources)]
        eq(e.deleted_rank, row.rank)
        close(e.deleted_score, row.score)
    summary = summarize(a, b)
    eq(summary.top_is_max.iloc[0], b[b.flow_rank.eq(1)].is_max_drop.sum())
    for name, frame in [("S11_entrants", a), ("S11_edges", b), ("S11_checks", audit),
                        ("S11_summary", summary)]:
        if args.write:
            frame.to_csv(HERE / (name + ".csv"), index=False, lineterminator="\n")
        expected = frame.replace({"": np.nan})
        actual = read(HERE, name)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                      rtol=1e-10, atol=1e-12)
    print(summary.to_string(index=False))
    print(f"Verified {len(a)} entrants, {len(b)} positive arrows, "
          f"{len(prior)} matching S5 single deletions and {audit.solves.sum()} full solves.")


if __name__ == "__main__":
    main()
