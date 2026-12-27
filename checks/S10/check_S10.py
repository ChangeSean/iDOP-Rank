"""Verify Table S10 from the extracted Tables directory. No caches or writes.

Run python -B check_S10.py with the S8/S9 requirements installed. The default
recalculates all pointwise intervals and empirical rankings. --quick reduces
only the number of simulated graphs regenerated to check rankings.
"""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import importlib
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

def locate_tables(parent):
    """Locate source tables when S10 is inside Tables or next to Tables."""
    for root in (parent, parent / "Tables"):
        if all((root / folder).is_dir() for folder in ("S1", "S2-S6", "S8", "S9")):
            return root
    raise FileNotFoundError("Extract S1, S2-S6, S8 and S9 beside S10 or under a sibling Tables folder.")


HERE = Path(__file__).resolve().parent
TABLES = locate_tables(HERE.parent)
METHODS = ["iDOP-Rank", "Input", "PPR", "RL", "nRL", "NP", "RWR", "DADA-C"]
BASE = ["idop_rank", "input", "ppr", "symmetric"]
HASH = np.array([sha256(f"g{i:03d}".encode()).hexdigest() for i in range(80)])
eq = np.testing.assert_array_equal


def check(ok, description):
    if not ok:
        raise ValueError(description)


def ranking_checks(graph, prior, pool, labels):
    """Iterate sparse fixed points without using the S10 direct linear solves."""
    a = sparse.csr_matrix(graph, dtype=float)
    w = a.maximum(a.T)
    d = w.sum(axis=1).A1
    ncomp, comp = connected_components(w, directed=False)
    isolated = d == 0
    w = w + sparse.diags(isolated.astype(float))
    degree = w.sum(axis=1).A1
    norm = sparse.diags(1 / np.sqrt(degree))
    s = (norm @ w @ norm).tocsr()
    transition = (w @ sparse.diags(1 / degree)).tocsr()
    p = prior / prior.sum()

    def propagate(mat, c):
        x = p.copy()
        for _ in range(300):
            y = (1 - c) * p + c * (mat @ x)
            if np.linalg.norm(y - x, np.inf) < 2e-16:
                return y
            x = y
        raise RuntimeError("Fixed point failed to converge")

    # Stationary mass is proportional to degree within each component.
    # Uniform starting mass assigns each component its fraction of all nodes.
    pi = np.zeros(len(p))
    for component in range(ncomp):
        ix = comp == component
        pi[ix] = degree[ix] * ix.mean() / degree[ix].sum()
    np.testing.assert_allclose(transition @ pi, pi, rtol=1e-12, atol=1e-15)
    walk = propagate(transition, 0.7)
    np.testing.assert_allclose(walk.sum(), 1., rtol=1e-12)
    # Ratios and their logarithms give the same order for positive values.
    raw = [propagate(s, 1 / 11), propagate(s, 0.7), walk, walk / pi]

    def order(key):
        result = np.empty(len(pool), int)
        result[sorted(range(len(pool)), key=key)] = np.arange(1, len(pool) + 1)
        return result

    ranks = [order(lambda i: (-x[pool[i]], labels[pool[i]])) for x in raw]

    def combined(i):
        pair = (ranks[2][i], ranks[3][i])
        if d[pool[i]] <= threshold:
            pair = pair[::-1]
        return (*pair, labels[pool[i]])

    threshold = d.mean()
    # The fourth temporary order enters only the candidate-degree combination.
    return np.column_stack(ranks[:3] + [order(combined)]), ncomp, int(isolated.sum())


def check_overlap(ids, truth):
    """Independently count shared hits via trial-by-node incidence vectors."""
    n, size = truth.shape
    selected = np.zeros((len(METHODS), n, size), dtype=bool)
    for j in range(len(METHODS)):
        selected[j, np.arange(n)[:, None], ids[:, j]] = True
    hits = (selected & truth).reshape(len(METHODS), -1).astype(float)
    intersection = hits @ hits.T
    totals = hits.sum(axis=1)
    union = totals[:, None] + totals[None, :] - intersection
    observed = pd.read_csv(HERE / "Hit_overlap.csv", index_col=0)
    eq(sorted(observed.index), sorted(METHODS))
    eq(observed.index, observed.columns)
    np.testing.assert_allclose(observed.loc[METHODS, METHODS].to_numpy(), intersection / union,
                               rtol=0, atol=5.01e-9)
    print("Verified all 64 inferred Modular hit Jaccard coefficients.")


@contextmanager
def source(folder, name):
    """Keep the package's S8 and S9 modules with matching names separate."""
    local = ["experiment", "generator", "ranking", "structures", "initial_score"]
    prior = {m: sys.modules.pop(m) for m in local if m in sys.modules}
    sys.path.insert(0, str(TABLES / folder))
    try:
        yield importlib.import_module(name)
    finally:
        sys.path.pop(0)
        for m in local:
            sys.modules.pop(m, None)
        sys.modules.update(prior)


def sample_simulations(tree, archive, quick):
    # Cover both endpoints of the seed range and the most disconnected Tree.
    selected = {0, 7999, int(archive["supplied_isolates"].argmax())}
    if not quick:
        selected.update(np.linspace(0, 7999, 12, dtype=int))
    with source(*(("S9", "structures") if tree else ("S8", "experiment"))) as sim:
        if not tree:
            with np.load(TABLES / "S8/S8_test.npz") as z:
                packed = z["arcs"]
        for i in sorted(selected):
            seed = int(archive["seed"][i])
            if tree:
                w, b, pulse, rep, can, x, prior = sim.model(seed, "narrow", "terminal")
                inferred = sim.infer(x)
                eq(sim.targets(w, b, pulse, rep, can), archive["truth"][i])
            else:
                w, b, pulse, rep, can, _, panels = sim.observation(seed)
                observed, flag = panels[0]
                baseline = observed[~flag].mean(axis=0)
                prior = abs(observed[flag].mean(axis=0) - baseline) / baseline
                inferred = np.unpackbits(packed[i], axis=-1).astype(bool)
                eq(sim.gettruth(w, b, pulse, rep, can, False), archive["truth"][i])
            for label, graph in [("inferred", inferred), ("supplied", w != 0)]:
                # Modular holds eligibility fixed. Tree selects on the scoring graph.
                pool = sim.eligible_pool(graph if tree else inferred, can)
                ids = archive[label + "_ids"][i]
                check(np.isin(ids, pool).all(), f"Out-of-pool pick at seed {seed}")
                rank, nc, ni = ranking_checks(graph, prior, pool, HASH)
                eq([nc, ni], [archive[label + "_components"][i], archive[label + "_isolates"][i]])
                eq(pool[np.argsort(rank, axis=0)[:2].T], ids[4:], err_msg=f"{seed} {label}")
    return len(selected) * 2


def masks(column):
    output = np.zeros((len(column), 80), dtype=bool)
    for i, text in enumerate(column):
        if text:
            output[i, np.fromstring(text.replace("g", ""), dtype=int, sep="|")] = True
    return output


def pairs(column):
    return np.array([s.replace("g", "").split("|") for s in column], dtype=int)


def simulations(study, quick):
    tree = study == "Tree"
    prefix = "S10_" + study.lower()
    with np.load(HERE / (prefix + "_picks.npz"), allow_pickle=False) as z:
        archive = dict(z)
    eq(archive["methods"], METHODS)
    start = 220000 if tree else 110000
    eq(archive["seed"], np.arange(start, start + 8000))
    ref = "S9/S9_confirmation_trials.csv.gz" if tree else "S1/S1_networks.csv"
    src = pd.read_csv(TABLES / ref, keep_default_na=False)
    eq(archive["seed"], src.seed)
    eq(archive["truth"], masks(src.targets if tree else src.true_low_nodes))
    if not tree:
        eq(archive["outside_both"], masks(src.inferred_outside_both))
        with np.load(TABLES / "S8/S8_test.npz") as z:
            eq(z["seed"], src.seed)
            eq(z["truth"], archive["truth"])
            pool = z["pool"]
            eq(pool, masks(src.pool))
            order = [list(z["methods"]).index(m) for m in ("idop", "zero", "ppr", "undirected")]
            picks = z["picks"][:, 0, list(z["names"]).index("rel_control")][:, order]
            eq(picks, archive["inferred_ids"][:, :4])
            eq(picks[:, 1], archive["supplied_ids"][:, 1])
    trials = {}
    for graph in ("inferred", "supplied"):
        ids = archive[graph + "_ids"]
        eq(ids.shape, (8000, len(METHODS), 2))
        check((ids.min() >= 0) and (ids.max() < 80) and (ids[:, :, 0] != ids[:, :, 1]).all(),
              f"Invalid nominations in {prefix} {graph}")
        components, isolates = (archive[graph + "_" + k] for k in ("components", "isolates"))
        eq(components.shape, (8000,))
        eq(isolates.shape, (8000,))
        eq(components, isolates + 1)
        check((isolates >= 0).all() and (isolates < 80).all(), "Invalid isolate counts")
        if not (tree and graph == "supplied"):
            eq(isolates, 0)
        row = np.arange(len(ids))[:, None, None]
        if not tree:
            check(pool[row, ids].all(), "Ineligible modular nomination")
        hits = archive["truth"][row, ids]
        for j, code in enumerate(BASE):
            if tree:
                key = ("inf_inf_" if graph == "inferred" else "sup_sup_") + code
                eq(ids[:, j], pairs(src[key + "_ids"]))
                eq(hits[:, j].sum(1), src[key])
            elif code != "input":
                key = ("inferred_" if graph == "inferred" else "generating_") + code
                eq(ids[:, j], pairs(src[key + "_picks"]))
                eq(hits[:, j].sum(1), src[key + "_hits"])
        panel = study + "_" + graph
        trials[panel, "all"] = hits.sum(2)
        if not tree and graph == "inferred":
            check_overlap(ids, archive["truth"])
            trials[panel, "complementary"] = (hits & archive["outside_both"][row, ids]).sum(2)
    count = sample_simulations(tree, archive, quick)
    print(f"{study}: checked all 8,000 paired trials and rescored {count} graphs.")
    return trials, pd.read_csv(HERE / (prefix + ".csv"))


def paired_checks(trials, table):
    # Each panel restarts the same seed, so a common bootstrap index matrix
    # verifies all five sets of marginal percentile intervals simultaneously.
    index = [(panel, endpoint, method) for panel, endpoint in trials for method in METHODS]
    eq(table[["panel", "endpoint", "method"]].to_numpy(), np.array(index))
    counts = np.hstack(list(trials.values()))
    diff = np.hstack([x[:, :1] - x for x in trials.values()])
    n = len(counts)
    for name, values in [("hits", counts.sum(0)), ("places", 2 * n),
                         ("difference", diff.sum(0)), ("more", (diff > 0).sum(0)),
                         ("fewer", (diff < 0).sum(0)), ("ties", (diff == 0).sum(0))]:
        eq(table[name].to_numpy(), values)
    for name, values in [("per_200", counts), ("gain_per_200", diff)]:
        np.testing.assert_allclose(table[name], values.sum(0) * 100 / n, rtol=0, atol=1e-12)
    rng = np.random.default_rng(1989)
    draws = np.empty((10000, diff.shape[1]))
    contrast = diff.astype(float)
    batch = 100
    offsets = np.arange(batch)[:, None] * n
    for start in range(0, len(draws), batch):
        indices = rng.integers(0, n, (batch, n)) + offsets
        weights = np.bincount(indices.ravel(), minlength=batch * n).reshape(batch, n)
        draws[start:start + batch] = (weights @ contrast) / (n / 100)
    limits = np.percentile(draws, [2.5, 97.5], axis=0).T
    # The published csv stores six significant digits.
    rounded = np.array([[float(f"{x:.6g}") for x in pair] for pair in limits])
    eq(table[["pointwise_lo", "pointwise_hi"]].to_numpy(), rounded)
    print(f"Verified {len(index)} estimates and pointwise intervals from 10,000 paired draws.")


def empirical():
    folder = TABLES / "S2-S6"
    nodes = pd.read_csv(folder / "S2_nodes.csv", float_precision="round_trip", low_memory=False)
    ranks = pd.read_csv(HERE / "S10_empirical_ranks.csv.gz")
    fields = ["study", "context", "gene", "symbol", "hit", "degree_best", "pagerank_best"]
    eq(list(ranks), fields + ["quota", "outside_both"] + METHODS)
    eligible = nodes[nodes.low & nodes.evaluable].sort_values(fields[:3]).reset_index(drop=True)
    pd.testing.assert_frame_equal(eligible[fields], ranks[fields], check_dtype=False)
    eq(ranks[METHODS[:4]].values, eligible[["idop_rank_position", "relative_input_rank",
                                          "ppr_rank", "symmetric_rank"]].values)
    eq(ranks.quota, (ranks.groupby(fields[:2]).gene.transform("size") + 9) // 10)
    eq(ranks.outside_both, ranks[["degree_best", "pagerank_best"]].min(axis=1) > ranks.quota)
    summaries = []
    for study, group in ranks.groupby("study"):
        species = "human" if study == "ProCan" else "yeast"
        edges = pd.read_csv(folder / f"S2_edges_{species}.csv")
        for context, selected in group.groupby("context"):
            x = nodes[(nodes.study == study) & (nodes.context == context)].set_index("gene").sort_index()
            u = x.index.get_indexer(edges.source)
            v = x.index.get_indexer(edges.target)
            graph = sparse.csr_matrix((np.ones(len(u)), (u, v)), shape=(len(x), len(x)))
            eq(graph.sum(0).A1 + graph.sum(1).A1, x.degree)
            pool = np.flatnonzero(x.low & x.evaluable)
            rank, nc, ni = ranking_checks(graph, x.p_relative.to_numpy(), pool, x.index.to_numpy())
            eq([nc, ni], [1, 0])
            eq(rank, selected[METHODS[4:]].to_numpy(), err_msg=context)
            eq(np.sort(selected[METHODS].values, axis=0),
               np.tile(np.arange(1, len(pool) + 1)[:, None], (1, len(METHODS))))
        for context, part in [("All", group), *group.groupby("context")]:
            for m in METHODS:
                shortlist = part[m] <= part.quota
                hit = shortlist & part.hit
                extra = hit & part.outside_both
                names = part.context + " / " + part.symbol
                summaries.append([study, context, m, shortlist.sum(), hit.sum(), extra.sum(),
                                  "|".join(names[hit]), "|".join(names[extra])])
    expected = pd.DataFrame(summaries, columns=["study", "context", "method", "places", "hits",
                                               "complementary", "names", "outside_ids"])
    observed = pd.read_csv(HERE / "S10_empirical.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(expected, observed, check_dtype=False, check_exact=True)
    print(f"Verified {len(ranks):,} empirical records and {len(expected)} hit and identity summaries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use fewer simulation spot checks.")
    parser.add_argument("--results", type=Path, default=HERE, help="Directory with all seven S10 data files.")
    args = parser.parse_args()
    HERE = args.results.resolve()
    a, b = simulations("Modular", args.quick)
    c, d = simulations("Tree", args.quick)
    paired_checks({**a, **c}, pd.concat([b, d], ignore_index=True))
    empirical()
