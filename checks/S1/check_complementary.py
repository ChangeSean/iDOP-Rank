"""Recount complementary hits and verify paired intervals from the S1 records."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "S1_complementary_pairs.csv"
COMPARATORS = ("Input", "PPR", "RL")


def nodes(field):
    return set(field.split("|")) if field else set()


def low_degree(seed):
    """Replay only the generating adjacency from S8, generator.system, density 1."""
    rng = np.random.default_rng(np.random.SeedSequence([71943, seed]).spawn(4)[0])
    module = rng.permutation(np.repeat(np.arange(4), 20))
    probability = np.where(module[:, None] == module, 0.075, 0.015)
    edges = rng.random((80, 80)) < probability
    np.fill_diagonal(edges, False)
    order = rng.permutation(80)
    edges[np.roll(order, -1), order] = True
    degree = edges.sum(0) + edges.sum(1)
    return {f"g{i:03d}" for i in np.flatnonzero(degree <= np.median(degree))}


def recount():
    networks = pd.read_csv(HERE / "S1_networks.csv", keep_default_na=False)
    pairs = pd.read_csv(HERE / "S1_transfer_pairs.csv")
    np.testing.assert_array_equal(networks.seed, np.arange(110000, 118000))
    assert not pairs.duplicated(["seed", "node"]).any()
    by_seed = defaultdict(list)
    for p in pairs.itertuples(index=False):
        by_seed[p.seed].append(p)
    assert set(by_seed) == set(networks.seed)

    totals = defaultdict(Counter)
    counts = []
    for r in networks.itertuples(index=False):
        top = nodes(r.top_eight_effects)
        truth = top & low_degree(r.seed)
        assert len(top) == 8 and truth == nodes(r.true_low_nodes), r.seed
        pool, hubs = nodes(r.pool), nodes(r.fixed_hubs)
        assert len(hubs) == 6 and pool.isdisjoint(hubs) and len(pool) == r.pool_size
        assert len(truth & pool) == r.available_true_low

        # This archived exclusion includes all ties at either second-place cutoff.
        outside = nodes(r.inferred_outside_both)
        degree = nodes(r.inferred_degree_in_pool_picks)
        pr = nodes(r.inferred_pagerank_picks)
        assert len(degree) == len(pr) == 2 and (degree | pr) <= pool
        assert outside <= pool and outside.isdisjoint(degree | pr)
        target = truth & outside

        rows = by_seed[r.seed]
        for slot in ("input_slot", "idop_slot"):
            assert sorted(getattr(p, slot) for p in rows if getattr(p, slot)) == [1, 2]
        initial = {p.node for p in rows if p.input_slot}
        final = nodes(r.inferred_idop_rank_picks)
        assert final == {p.node for p in rows if p.idop_slot}
        ppr, rl = nodes(r.inferred_ppr_picks), nodes(r.inferred_symmetric_picks)
        selections = (final, initial, ppr, rl)
        assert all(len(s) == 2 and s <= pool for s in selections)
        assert (len(final & truth), len(ppr & truth), len(rl & truth)) == (
            r.inferred_idop_rank_hits, r.inferred_ppr_hits, r.inferred_symmetric_hits)
        counts.append([len(s & target) for s in selections])

        for p in rows:
            node = p.node
            assert node in initial | final and p.block == r.block
            if p.idop_slot:
                assert node == r.inferred_idop_rank_picks.split("|")[p.idop_slot - 1]
            status = ("retained" if node in initial & final else
                      "added" if node in final else "lost")
            assert p.status == status
            assert (p.true_low_hit, p.top_eight_hit, p.outside_both) == (
                node in truth, node in top, node in outside)
            c = totals[status]
            c["nominations"] += 1
            c["true_low_hits"] += int(node in truth)
            c["outside_both_nominations"] += int(node in outside)
            if node in target:
                c["outside_both_hits"] += 1
                c["also_RL"] += int(node in rl)
                c["also_PPR"] += int(node in ppr)
                c["neither"] += int(node not in rl | ppr)

    totals["initial"] = totals["retained"] + totals["lost"]
    totals["final"] = totals["retained"] + totals["added"]
    summary = pd.read_csv(HERE / "S1_transfer_summary.csv", index_col="status")
    assert set(summary.index) == set(totals)
    for col in ("nominations", "true_low_hits", "outside_both_nominations", "outside_both_hits"):
        np.testing.assert_array_equal(summary[col], [totals[s][col] for s in summary.index])
    hits = np.asarray(counts, dtype=np.int64)
    np.testing.assert_array_equal(hits.sum(0), [3763, 3712, 3621, 3758])
    for status, ref in [("added", (322, 294, 93, 23)), ("lost", (271, 27, 146, 109))]:
        observed = tuple(totals[status][k] for k in ("outside_both_hits", "also_RL", "also_PPR", "neither"))
        assert observed == ref
        print(status, "complementary hits, also RL, also PPR, neither", observed)
    return hits


def paired_summary(hits):
    diff = hits[:, [0]] - hits[:, 1:]
    rng = np.random.default_rng(1989)
    # Each row is a complete network. Use the same draws across all contrasts.
    boot = np.empty((10000, len(COMPARATORS)))
    for start in range(0, len(boot), 100):
        draws = rng.integers(len(hits), size=(100, len(hits)))
        boot[start:start + 100] = diff[draws].mean(axis=1)
    # Two places per network imply 100 networks per 200 places.
    lo, hi = np.quantile(100 * boot, [0.025, 0.975], axis=0)
    return pd.DataFrame({
        "comparator": COMPARATORS,
        "idop_hits": hits[:, 0].sum(),
        "comparator_hits": hits[:, 1:].sum(0),
        "difference": diff.sum(0),
        "per_200": 100 * diff.mean(0),
        "lo_95_pointwise": lo,
        "hi_95_pointwise": hi,
        "networks_more": (diff > 0).sum(0),
        "networks_fewer": (diff < 0).sum(0),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate S1_complementary_pairs.csv")
    args = parser.parse_args()
    result = paired_summary(recount())
    if args.write:
        result.to_csv(OUTPUT, index=False, float_format="%.5f")
    pd.testing.assert_frame_equal(pd.read_csv(OUTPUT), result, rtol=0, atol=1e-10)
    print(result.to_string(index=False))
    print("S1 complementary counts and paired pointwise intervals verified.")
