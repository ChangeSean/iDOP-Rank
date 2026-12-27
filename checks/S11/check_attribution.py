"""Rebuild the single-edge certificates from S2 and check them against the S11 refits.

Run python -B S11/check_attribution.py to verify S11_local.csv.
Add --write to regenerate the CSV. Use --source PATH for an external S2-S6 folder.
"""
import argparse
import itertools
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from retention import local_bounds

HERE = Path(__file__).resolve().parent
KEY = ["study", "context", "gene"]
EDGE = KEY + ["source"]
Q = 0.1


def locate(folder):
    choices = [folder] if folder else [HERE.parent / "S2-S6", HERE.parent / "Tables/S2-S6"]
    for path in choices:
        if all((path / ("S2_" + item + ".csv")).is_file()
               for item in ("nodes", "edges_human", "edges_yeast")):
            return path.resolve()
    raise FileNotFoundError("Supply S2-S6 with --source or extract it alongside S11 or in Tables.")


def read(folder, name):
    return pd.read_csv(folder / (name + ".csv"), low_memory=False, float_precision="round_trip")


def predict(nodes, arcs):
    """Use only baseline inputs, scores, graph endpoints and the candidate pool."""
    v = nodes.set_index("gene").sort_index()
    assert v.index.is_unique
    s, t = (v.index.get_indexer(arcs[key]) for key in ("source", "target"))
    assert min(s.min(), t.min()) >= 0
    p, r = v.p_relative.to_numpy(), v.idop_score.to_numpy()
    pool = np.flatnonzero(v.low & v.evaluable)
    k = (len(pool) + 9) // 10
    assert 0 < k < len(pool)

    def order(x):
        return pool[np.argsort(-x[pool], kind="stable")]

    final = order(r)
    entrants = np.setdiff1d(final[:k], order(p)[:k])
    margin = np.full(len(v), np.nan)
    margin[entrants] = r[entrants] - r[final[k]]
    bounds = local_bounds(p, r, s, t, margin, strength=Q)
    flow = Q * np.maximum(0., r[s] - r[t])
    for i in entrants:
        active = np.flatnonzero((t == i) & (flow > 0))
        assert (flow[active] > 2 * Q * bounds["eps"]).all()
        for e in active:
            j = s[e]
            yield dict(gene=v.index[i], source=v.index[j], active=len(active),
                       source_input=p[j], flow0=flow[e], gap=margin[i],
                       original=bounds["original"][e], count_only=bounds["count_only"][e],
                       drop_bound=bounds["drop_bound"][e], local_limit=bounds["local_limit"][e],
                       local=bounds["local"][e])


def compare(predictions):
    # Only now load the deletion outcomes and archived margins.
    edges = read(HERE, "S11_edges")
    margins = read(HERE, "S11_margins")
    df = predictions.merge(edges, on=EDGE, validate="one_to_one").merge(
        margins[EDGE + ["baseline_margin", "certified_retained"]], on=EDGE, validate="one_to_one")
    assert len(df) == len(edges) == len(margins) == len(predictions) == 1167
    np.testing.assert_allclose(df.flow, df.flow0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(df.baseline_margin, df.gap, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(df.active, df.groupby(KEY).source.transform("size"))
    assert df.original.equals(df.certified_retained)
    assert not (df.original & ~df.count_only).any()
    assert not (df.count_only & ~df.local).any()
    assert not (df.local & df.out).any()
    assert not (df.score_drop > df.drop_bound + 1e-9).any()
    cols = ["out", "original", "count_only", "local"]
    counts = df[cols].sum()
    np.testing.assert_array_equal(counts.to_numpy(), [173, 629, 880, 979])
    print(df.groupby("study")[cols].sum().to_string())
    print(f"Retained {sum(~df.out)}/{len(df)}. Certified via twice flow, input count and "
          f"local bounds: {counts.original}, {counts.count_only}, {counts.local}.")
    print(f"Local test unresolved: {sum(~df.local)}. False retention certificates: 0.")
    print("Smallest absolute gap to the local bound:", min(abs(df.gap - df.local_limit)))

    group = df[df.active >= 2].groupby(KEY)
    assert len(group) == 213
    for metric, expected in [("source_input", (160, 62)), ("flow0", (213, 68))]:
        leaders = df.loc[group[metric].idxmax()]
        assert (group[metric].transform("max") == df.loc[df.active >= 2, metric]).sum() == len(group)
        matches = int(leaders.is_max_drop.sum())
        exits = int(leaders.out.sum())
        assert (matches, exits) == expected
        print(f"Choose by {metric}: largest score drop {matches}/{len(group)}, "
              f"shortlist exits {exits}/{len(group)}.")
    print(f"At least one single-edge exit: {group.out.any().sum()}/{len(group)}. "
          f"Expected exits for uniform edge choice: {group.out.mean().sum():.6f}.")
    pairs = discordant = 0
    for _, part in group:
        ordered = part.sort_values("flow0", ascending=False)
        for v, w in itertools.combinations(ordered.itertuples(), 2):
            pairs += 1
            discordant += int(v.score_drop <= w.score_drop)
    print(f"Within-entrant pairs: {pairs}, discordant or tied drops: {discordant}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Path to S2-S6 containing the original CSVs")
    parser.add_argument("--write", action="store_true", help="Regenerate S11_local.csv before verification")
    args = parser.parse_args()
    source = locate(args.source)
    data = read(source, "S2_nodes")
    graphs = {}
    for study, kind in [("Natural isolates", "yeast"), ("ProCan", "human")]:
        g = read(source, "S2_edges_" + kind)
        pairs = set(zip(g.source, g.target))
        assert len(pairs) == len(g) and all(i != j for i, j in pairs)
        reciprocal = sum((j, i) in pairs for i, j in pairs)
        print(f"{kind}: {reciprocal}/{len(g)} arrows with reciprocal partners "
              f"({reciprocal / len(g):.2%}).")
        graphs[study] = g
    rows = []
    for (study, context), frame in data.groupby(["study", "context"]):
        for row in predict(frame, graphs[study]):
            rows.append(dict(study=study, context=context, **row))
    result = pd.DataFrame(rows)
    compare(result)
    if args.write:
        result.to_csv(HERE / "S11_local.csv", index=False, lineterminator="\n")
    stored = read(HERE, "S11_local")
    pd.testing.assert_frame_equal(stored, result, check_exact=False, rtol=0, atol=1e-12)
    print(f"Verified all {len(result)} rows of S11_local.csv.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks.")
    main()
