"""Apply iDOP-Rank and comparators to saved graphs and evaluate the two supplementary positions in Table S1."""
from hashlib import sha256
import numpy as np
import pandas as pd
from ranking import graph, scores


def _paired_interval(delta, draws):
    """Resample intact networks, with both rankings evaluated on the same draws."""
    return np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])


def _summarize(t):
    expected = {"degree_extension": 0.30, "degree_in_pool": 0.39, "idop_rank": 1.13,
                "ppr": 1.19, "pagerank": 0.36, "symmetric": 1.12}
    draws = np.random.default_rng(96483).integers(100, size=(5000, 100))
    results = []
    assert t.groupby("seed").hub_genes.nunique().eq(1).all()
    for name, part in t.groupby("scoring_graph"):
        totals = part.pivot(index="seed", columns="method", values="total_hits").sort_index()
        assert len(totals) == 100 and set(totals) == set(expected)
        for method in totals:
            v = part[part.method == method].set_index("seed").sort_index()
            assert v.index.equals(totals.index)
            # Each count uses only the two supplementary places in one network.
            delta = v.idop_rank_minus_method_true_low.to_numpy()
            lo, hi = _paired_interval(delta, draws)
            count = int(v.true_low_added_hits.sum())
            # Keep the recovery of all hits across eight places as a separate outcome.
            all_delta = (totals.idop_rank - totals[method]).to_numpy()
            all_lo, all_hi = _paired_interval(all_delta, draws)
            if name == "inferred":
                np.testing.assert_allclose(totals[method].mean(), expected[method])
                assert count == dict(idop_rank=53, degree_extension=4, degree_in_pool=8,
                                     pagerank=7, ppr=52, symmetric=52)[method]
            if method == "ppr":
                np.testing.assert_allclose(all_delta.mean(), -0.06 if name == "inferred" else 0.16)
                np.testing.assert_allclose(delta.mean(), 0.01 if name == "inferred" else 0.32)
            if method == "idop_rank":
                assert v.outside_both_true_low_hits.sum() == 52
            results.append(dict(
                scoring_graph=name, method=method, networks=len(v),
                true_low_hits_in_200=count, true_low_per_two=count / len(v),
                true_low_yield=count / (2 * len(v)),
                idop_rank_minus_method_true_low=delta.mean(), true_low_ci_low=lo, true_low_ci_high=hi,
                idop_rank_wins=(delta > 0).sum(), ties=(delta == 0).sum(), idop_rank_losses=(delta < 0).sum(),
                shared_true_low=v.shared_true_low.sum(),
                idop_rank_only_true_low=v.idop_rank_only_true_low.sum(),
                other_only_true_low=v.other_only_true_low.sum(),
                outside_both_true_low_hits=v.outside_both_true_low_hits.sum(),
                outside_both_n=v.outside_both_n.sum(),
                degree_best_n=v.degree_best_n.sum(), pagerank_best_n=v.pagerank_best_n.sum(),
                random_true_low_expected_in_200=v.random_true_low_expected.sum(),
                mean_hits=totals[method].mean(), idop_rank_minus_method=all_delta.mean(),
                ci_low=all_lo, ci_high=all_hi, both_shared_with_idop_rank=(v.shared_with_idop_rank == 2).sum()))
    return pd.DataFrame(results)


def simulation(inputs, output):
    """Use the same inferred hubs and candidate pool for both scoring graphs."""
    nodes = pd.read_csv(inputs / "simulation_nodes.csv.gz", float_precision="round_trip")
    edges = pd.read_csv(inputs / "simulation_edges.csv.gz")
    graphs = dict(tuple(edges.groupby(["seed", "graph"])))
    fit = pd.read_csv(inputs / "simulation_fit.csv").set_index("seed")
    rows = []
    for seed, a in nodes.groupby("seed"):
        a = a.sort_values("gene").reset_index(drop=True)
        names = a.gene.to_numpy()
        keys = np.array([sha256(g.encode()).hexdigest() for g in names])
        p = a.abundance.to_numpy()
        G = {k: graph(names, graphs[(seed, k)]) for k in ["inferred", "generating"]}
        d = {k: g.getnnz(axis=0) + g.getnnz(axis=1) for k, g in G.items()}
        common = G["inferred"].multiply(G["generating"]).nnz
        cans = np.flatnonzero(a.eligible)
        ordered = cans[np.lexsort((keys[cans], -d["inferred"][cans]))]
        hubs = ordered[:6]
        tail = ordered[6:]
        low = tail[d["inferred"][tail] <= np.median(d["inferred"])]
        assert len(low) >= 2
        truth = np.zeros(len(a), bool)
        truth[cans[np.argsort(-a.ko_effect.to_numpy()[cans], kind="stable")[:8]]] = True
        assert len(cans) == 72 and truth.sum() == 8
        true_low_hit = truth & (d["generating"] <= np.median(d["generating"]))
        # Expected number of true low-degree hits in two uniform draws without replacement.
        expected = 2 * true_low_hit[low].sum() / len(low)

        def gene_list(indices):
            return "|".join(sorted(names[list(indices)])) if len(indices) else ""

        for k, g in G.items():
            values, _, _ = scores(g, p)
            # The original inferred-degree ordering already resolves ties by hash.
            selections = {"degree_extension": tail[:2], "degree_in_pool": low[:2]}
            for method, v in values.items():
                if method != "degree":
                    selections[method] = low[np.lexsort((keys[low], -v[low]))[:2]]
            # Give each tied candidate its best rank: at most one score strictly higher.
            # The threshold includes all nodes tied at the second position.
            pr = values["pagerank"]
            degree_best = set(low[d["inferred"][low] >= d["inferred"][low[1]]])
            pagerank_best = set(low[pr[low] >= np.sort(pr[low])[-2]])
            assert degree_best.issuperset(selections["degree_in_pool"])
            assert pagerank_best.issuperset(selections["pagerank"])
            f = selections["idop_rank"]
            f_hits = set(f[true_low_hit[f]])
            for method, z in selections.items():
                assert len(set(z)) == 2 and not set(z).intersection(hubs)
                hits = set(z[true_low_hit[z]])
                outside = set(z) - degree_best - pagerank_best
                rows.append(dict(
                    seed=seed, scoring_graph=k, method=method, eligible_low=len(low),
                    eligible_low_hits=truth[low].sum(), eligible_true_low_hits=true_low_hit[low].sum(),
                    random_true_low_expected=expected,
                    hub_genes="|".join(names[hubs]), added_genes="|".join(names[z]),
                    true_low_added_hits=len(hits), true_low_added_genes=gene_list(hits),
                    shared_true_low=len(hits & f_hits), shared_true_low_genes=gene_list(hits & f_hits),
                    idop_rank_only_true_low=len(f_hits - hits),
                    idop_rank_only_true_low_genes=gene_list(f_hits - hits),
                    other_only_true_low=len(hits - f_hits),
                    other_only_true_low_genes=gene_list(hits - f_hits),
                    idop_rank_minus_method_true_low=len(f_hits) - len(hits),
                    outside_both_true_low_genes=gene_list(hits & outside),
                    outside_both_true_low_hits=len(hits & outside), outside_both_n=len(outside),
                    degree_best_n=len(degree_best), pagerank_best_n=len(pagerank_best),
                    hub_hits=truth[hubs].sum(), added_hits=truth[z].sum(),
                    total_hits=truth[hubs].sum() + truth[z].sum(),
                    shared_with_idop_rank=len(set(z) & set(f)),
                    edge_precision=common / G["inferred"].nnz, edge_recall=common / G["generating"].nnz,
                    median_power_r2=fit.loc[seed, "curve_r2_median"]))
    t = pd.DataFrame(rows)
    summary = _summarize(t)
    t.to_csv(output / "Table_S1_simulations.csv", index=False)
    summary.to_csv(output / "Table_S1_summary.csv", index=False)
    print("S1 verified across 100 networks and both scoring graphs.", flush=True)
