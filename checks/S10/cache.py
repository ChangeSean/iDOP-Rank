"""Restore the 8,000 S1 test cases from the original S8 archive and code.

Install Tables/S8/requirements.txt, then run
    python -B cache.py --tables path/to/Tables --output simulation_cache.npz

A and G are Boolean adjacency matrices [network, target, source]. A contains
the archived inferred graphs. G contains the original generating graphs.
p is absolute mean change divided by control mean, before any normalization.
The rows of each array follow seed. No new test networks are sampled.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd


def initialize(s8):
    global experiment
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(s8))
    import experiment
    experiment.init()


def restore(job):
    seed, A = job
    w, _, _, _, eligible, _, panels = experiment.observation(seed)
    G = w != 0
    x, z = panels[0]
    assert x.shape == (48, 80) and z.sum() == 24
    # S8 experiment.statistics, delta_raw, followed by joint.custom, rel_control.
    reference = x[~z].mean(0)
    p = np.abs(x[z].mean(0) - reference) / reference
    pool = experiment.eligible_pool(A, eligible)
    can = np.flatnonzero(eligible)
    hubs = can[np.lexsort((experiment.HASH[can], -experiment.degree(A)[can]))][:6]
    # Retain the inferred-graph pool and fixed hubs when only the scoring graph changes.
    picks = np.stack([experiment.rank(B, p[:, None], pool)[0] for B in (A, G)])
    return G, p, pool, hubs, picks


def ids(indices):
    return "|".join(f"g{i:03d}" for i in indices)


def main(args):
    start = time.monotonic()
    s1, s8 = args.tables.resolve() / "S1", args.tables.resolve() / "S8"
    meta = json.loads((s1 / "S1_provenance.json").read_text(encoding="utf-8"))
    archive = s8 / "S8_test.npz"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert digest == meta["sha256"]
    print(f"S8_test.npz SHA-256 {digest} matches S1 provenance.", flush=True)
    with np.load(archive, allow_pickle=False) as saved:
        seed = saved["seed"]
        A = np.unpackbits(saved["arcs"], axis=-1).astype(bool)
        pool = saved["pool"]
        truth = saved["truth"]
        assert list(saved["methods"]) == ["idop", "ppr", "undirected", "zero"]
        picks = saved["picks"][:, 0, list(saved["names"]).index("rel_control")]
    records = pd.read_csv(s1 / "S1_networks.csv", keep_default_na=False)
    pairs = pd.read_csv(s1 / "S1_transfer_pairs.csv")
    original = (pairs.query("input_slot > 0").sort_values(["seed", "input_slot"])
                .groupby("seed").node.agg("|".join))
    np.testing.assert_array_equal(seed, np.arange(110000, 118000))
    np.testing.assert_array_equal(seed, records.seed)
    np.testing.assert_array_equal(seed, original.index)
    assert A.shape == (8000, 80, 80) and not A.diagonal(axis1=1, axis2=2).any()
    G = np.empty_like(A)
    p = np.empty((len(seed), 80), dtype=np.float64)
    print(f"Restoring {len(seed)} input panels with {args.workers} workers.", flush=True)
    jobs = zip(map(int, seed), A)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(s8,)) as executor:
        results = executor.map(restore, jobs, chunksize=25)
        for i, row in enumerate(records.itertuples(index=False)):
            G[i], p[i], candidates, hubs, selected = next(results)
            assert ids(np.sort(candidates)) == ids(np.flatnonzero(pool[i])) == row.pool, row.seed
            assert ids(hubs) == row.fixed_hubs, row.seed
            assert np.array_equal(selected[0], picks[i]), row.seed
            assert ids(selected[0, 3]) == original.iloc[i], row.seed
            for graph, sel in zip(("inferred", "generating"), selected):
                for method, pair in zip(("idop_rank", "ppr", "symmetric"), sel):
                    assert ids(pair) == getattr(row, f"{graph}_{method}_picks"), (row.seed, graph, method)
            degree = G[i].sum(0) + G[i].sum(1)
            top = set(row.top_eight_effects.split("|"))
            low = np.flatnonzero(degree <= np.median(degree))
            target = sorted(top & set(ids(low).split("|")))
            assert "|".join(target) == ids(np.flatnonzero(truth[i])) == row.true_low_nodes, row.seed
            if (i + 1) % 1000 == 0:
                print(f"Checked {i + 1} networks in {time.monotonic()-start:.1f}s.", flush=True)
    overlap = (A & G).sum((1, 2))
    np.testing.assert_allclose(overlap / A.sum((1, 2)), records.edge_precision, atol=1e-10, rtol=0)
    np.testing.assert_allclose(overlap / G.sum((1, 2)), records.edge_recall, atol=1e-10, rtol=0)
    assert np.isfinite(p).all() and p.min() >= 0 and (p.sum(1) > 0).all()
    print("Verified all pools, hubs, true low-degree hits, edge precision and recall, "
          "and both nominations for Input, iDOP-Rank, PPR and RL.", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as f:
        np.savez_compressed(f, A=A, p=p, seed=seed, G=G)
    with np.load(args.output, allow_pickle=False) as check:
        for key, value in (("seed", seed), ("A", A), ("G", G), ("p", p)):
            assert np.array_equal(check[key], value)
            print(key, value.shape, value.dtype)
    print(f"Verified {args.output.name} in {time.monotonic()-start:.1f}s.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True, help="Extracted Tables directory")
    parser.add_argument("--output", type=Path, default=Path("simulation_cache.npz"))
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args())
