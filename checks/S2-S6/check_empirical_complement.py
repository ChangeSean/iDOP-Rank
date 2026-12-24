"""Reconstruct matched low-degree hit sets from S2 and check S4_complementary.csv."""
import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "S4_complementary.csv"
KEY = ["study", "context"]
RANK = {
    "iDOP-Rank": "idop_rank_position", "Input": "relative_input_rank",
    "PPR": "ppr_rank", "RL": "symmetric_rank",
    "Degree": "degree_rank", "PageRank": "pagerank_rank",
}
S4 = {"iDOP-Rank": "idop_rank", "PPR": "ppr", "RL": "symmetric",
      "Degree": "degree", "PageRank": "pagerank"}
NETWORK = ["iDOP-Rank", "PPR", "RL"]
FOUR = NETWORK + ["Input"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load():
    nodes = pd.read_csv(ROOT / "S2_nodes.csv")
    data = nodes.loc[nodes.low & nodes.evaluable].copy()
    for id_col in ["gene", "symbol"]:
        check(not data.duplicated(KEY + [id_col]).any(), f"Duplicate {id_col} within context")
    check(data.hit.isin([True, False]).all(), "Missing or invalid screen label")
    data["hit"] = data.hit.eq(True)
    ids = KEY + ["gene", "symbol"]
    pheno = pd.read_csv(ROOT / "S2_phenotypes.csv")
    pd.testing.assert_frame_equal(
        data.loc[data.hit, ids].sort_values(ids).reset_index(drop=True),
        pheno[ids].sort_values(ids).reset_index(drop=True), check_dtype=False)

    # The quota is fixed before the topology filter. Keep the original tie breaks.
    pools = data.groupby(KEY).gene.transform("size")
    data["k"] = (pools + 9) // 10
    for name, col in RANK.items():
        check(data[col].groupby([data.study, data.context]).rank(method="min").eq(data[col]).all()
              and not data.duplicated(KEY + [col]).any(), f"Invalid {col} ranks")
        data[name] = data[col].le(data.k)
    for col in ["degree", "pagerank"]:
        best = data[col + "_best"]
        check((best.ge(1) & best.le(data[col + "_rank"])).all(), f"Invalid {col} ties")
    data["outside"] = data.degree_best.gt(data.k) & data.pagerank_best.gt(data.k)
    data["n_four"] = data[FOUR].sum(axis=1)
    data["n_network"] = data[NETWORK].sum(axis=1)
    return data


def verify_sources(data):
    # S4 covers the graph-based rankings. S5 independently records the input list.
    methods = pd.read_csv(ROOT / "S4_methods.csv", keep_default_na=False)
    methods = methods.set_index(KEY + ["method"])
    fixed = pd.read_csv(ROOT / "S5_fixed_input_counts.csv", keep_default_na=False)
    fixed = fixed.set_index(KEY + ["status"])
    check(methods.index.is_unique and fixed.index.is_unique, "Duplicate reference rows in S4 or S5")
    for key, group in data.groupby(KEY):
        k = int(group.k.iloc[0])
        for name, code in S4.items():
            row = methods.loc[(*key, code)]
            names = set(group.loc[group[name] & group.hit, "symbol"])
            check((row.pool, row.positives, row.k, row.hits) ==
                  (len(group), group.hit.sum(), k, len(names)) and
                  names == set(filter(None, row.symbols.split("|"))), f"S4 mismatch: {key} {name}")
        for status, mask in [("retained", group.Input & group["iDOP-Rank"]),
                             ("exited", group.Input & ~group["iDOP-Rank"]),
                             ("entered", ~group.Input & group["iDOP-Rank"])]:
            row = fixed.loc[(*key, status)]
            names = set(group.loc[mask & group.hit, "symbol"])
            check((row.quota, row.n, row.screen_hits, row.outside_both, row.outside_both_hits) ==
                  (k, mask.sum(), len(names), (mask & group.outside).sum(),
                   (mask & group.outside & group.hit).sum()) and
                  names == set(filter(None, row.screen_hit_names.split("|"))), f"S5 mismatch: {key} {status}")


def summarize(group, study, context=None):
    # Group memberships are computed within each context before pooling.
    total = context is None
    k = group.groupby("context").k.first().sum()
    labels = group.context + " / " + group.symbol if total else group.symbol

    def names(mask):
        return "|".join(sorted(labels[mask]))

    for method in RANK:
        selected = group[method]
        check(selected.sum() == k, f"Quota mismatch: {study} {context} {method}")
        hits = selected & group.hit
        outside = selected & group.outside
        extra = hits & group.outside
        yield dict(
            study=study, scope="study" if total else "context", context=context or "",
            method=method, pool=len(group), positives=group.hit.sum(), k=k,
            hits=hits.sum(), hit_ids=names(hits),
            outside_both_pool=group.outside.sum(),
            outside_both_positives=(group.outside & group.hit).sum(),
            outside_both_n=outside.sum(), outside_both_hits=extra.sum(),
            outside_both_ids=names(extra),
            shared_ids=names(extra & group.n_four.ge(2)),
            all_four_ids=names(extra & group.n_four.eq(4)),
            only_ids=names(extra & group.n_four.eq(1)),
            only_among_three_network_ids=names(extra & group.n_network.eq(1)) if method in NETWORK else "",
            absent_from_input_ids=names(extra & ~group.Input),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the CSV before checking it.")
    args = parser.parse_args()
    data = load()
    verify_sources(data)
    rows = [row for study, group in data.groupby("study") for row in summarize(group, study)]
    rows.extend(row for key, group in data.groupby(KEY) for row in summarize(group, *key))
    expected = pd.DataFrame(rows)
    if args.write:
        expected.to_csv(OUT, index=False, lineterminator="\n")
    observed = pd.read_csv(OUT, keep_default_na=False)
    pd.testing.assert_frame_equal(expected, observed, check_dtype=False, check_exact=True)
    print(f"Verified {len(expected)} rows across {data.groupby(KEY).ngroups} contexts.")
    print(expected.loc[expected.scope.eq("study"), [
        "study", "method", "k", "hits", "outside_both_n", "outside_both_hits", "outside_both_ids"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
