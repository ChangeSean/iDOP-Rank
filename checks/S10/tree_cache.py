"""Restore Figure 3d Tree confirmation data with the supplied S9 code.

Run python -B tree_cache.py --tables path/to/Tables --output tree_cache.npz
with the package versions specified in Tables/S9/requirements.txt.

A (inferred) and G (supplied) use [network, target, source]. p is the
unnormalized relative change. can marks all nonreporters before degree or
hub selection. truth marks true low-degree hits, using the generating graph.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components


def initialize(s9):
    global sim
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(s9))
    import structures as sim
    sim.init()


def restore(seed):
    w, b, pulse, rep, can, X, p = sim.model(seed, "narrow", "terminal")
    A, G = sim.infer(X), w != 0
    truth = sim.targets(w, b, pulse, rep, can)
    picks = {}
    connectivity = []
    for key, graph in (("sup_sup", G), ("inf_inf", A)):
        # In Figure 3d each graph defines its own pool and ranking.
        pool = sim.eligible_pool(graph, can)
        sparse = sim.csr_matrix(graph.astype(float))
        scores = sim.scores(sparse, p)[0]
        scores["input"] = p
        for method in sim.REPEAT:
            picks[key + "_" + method] = sim.choose(scores[method], pool)
        weak = connected_components(sparse, directed=True, connection="weak", return_labels=False)
        strong = connected_components(sparse, directed=True, connection="strong", return_labels=False)
        isolates = int(np.sum(sim.degree(graph) == 0))
        connectivity.append((weak, strong, isolates))
    return A, G, p, can, truth, sim.outcomes(truth, picks), connectivity


def main(args):
    start = time.monotonic()
    s9 = args.tables.resolve() / "S9"
    trials = pd.read_csv(s9 / "S9_confirmation_trials.csv.gz", keep_default_na=False)
    seed = trials.seed.to_numpy()
    np.testing.assert_array_equal(seed, np.arange(220000, 228000))
    A = np.empty((len(seed), 80, 80), dtype=bool)
    G = np.empty_like(A)
    p = np.empty((len(seed), 80), dtype=np.float64)
    can = np.empty_like(p, dtype=bool)
    truth = np.empty_like(can)
    counts = np.empty((len(seed), 2, 3), dtype=int)
    print(f"Restoring {len(seed)} Tree networks with {args.workers} workers.", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(s9,)) as executor:
        results = executor.map(restore, map(int, seed), chunksize=12)
        for i, row in enumerate(trials.itertuples(index=False)):
            A[i], G[i], p[i], can[i], truth[i], outcome, counts[i] = next(results)
            for key, value in outcome.items():
                assert getattr(row, key) == value, (row.seed, key, getattr(row, key), value)
            if (i + 1) % 1000 == 0:
                print(f"Checked {i + 1} networks in {time.monotonic()-start:.1f}s.", flush=True)
    assert (can.sum(1) == 72).all() and not (truth & ~can).any()
    assert np.isfinite(p).all() and p.min() >= 0 and (p.sum(1) > 0).all()
    assert (G.sum((1, 2)) == 240).all()
    assert not (G & G.transpose(0, 2, 1)).any()
    assert not A.diagonal(axis1=1, axis2=2).any()
    summary = pd.read_csv(s9 / "S9_confirmation.csv")
    for r in summary.itertuples(index=False):
        if r.method.startswith(("sup_sup_", "inf_inf_")):
            hits = int(trials[r.method].sum())
            assert hits == r.hits and hits / 80 == r.per_200
            print(r.method, hits)
    print("All S9 target sets, ordered pairs and hit counts matched across both Figure 3d regimes.")
    for j, name in enumerate(("G supplied", "A inferred")):
        weak, strong, isolates = counts[:, j].T
        print(f"{name}: {len(seed)} graphs. Multiple weak components: {(weak > 1).sum()}. "
              f"Multiple nontrivial weak components: {(weak - isolates > 1).sum()}. "
              f"Graphs with isolates: {(isolates > 0).sum()}. Isolated nodes: {isolates.sum()}. "
              f"Maximum isolates per graph: {isolates.max()}. "
              f"Multiple strong components: {(strong > 1).sum()}.", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = dict(A=A, G=G, p=p, seed=seed, can=can, truth=truth)
    with args.output.open("wb") as f:
        np.savez_compressed(f, **data)
    with np.load(args.output, allow_pickle=False) as check:
        for key, value in data.items():
            assert np.array_equal(check[key], value)
            print(key, value.shape, value.dtype)
    print(f"Verified {args.output.name} in {time.monotonic()-start:.1f}s.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True, help="Extracted Tables directory")
    parser.add_argument("--output", type=Path, default=Path("tree_cache.npz"))
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args())
