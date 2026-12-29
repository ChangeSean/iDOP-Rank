"""Compute the Figure 6 setting selection from nomination IDs and hit IDs."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY = ("structure", "reporters", "regime")
METHODS = ("idop_rank", "ppr", "symmetric")
SOURCES = ("inferred", "supplied")
SETTINGS = {(shape, "any") for shape in (
    "random", "reciprocal", "modular", "fan_in", "fan_out", "layers", "widen", "narrow", "neck"
)} | {(shape, "terminal") for shape in ("layers", "widen", "narrow", "neck")}
PLOTTED = {("modular", "any"), ("fan_in", "any"), ("fan_out", "any"), ("narrow", "terminal")}


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def key(row):
    return tuple(row[k] for k in KEY)


def ids(field):
    values = [int(v) for v in field.split("|")] if field else []
    assert len(set(values)) == len(values) and all(0 <= x < 80 for x in values), field
    return set(values)


def summarize(records):
    trials = defaultdict(dict)
    for row in records:
        group, seed = key(row), int(row["seed"])
        assert seed not in trials[group], (group, seed)
        truth = ids(row["targets"])
        assert len(truth) <= 8
        for method in METHODS:
            picks = ids(row[method+"_ids"])
            assert len(picks) == 2 and len(truth & picks) == int(row[method]), (group, seed, method)
        trials[group][seed] = row
    assert set(trials) == {(*cell, source) for cell in SETTINGS for source in SOURCES}
    for group, batch in trials.items():
        assert set(batch) == set(range(200000, 200240))
        for seed, row in batch.items():
            assert row["targets"] == trials[(*group[:2], "supplied")][seed]["targets"]

    out = []
    for group, batch in sorted(trials.items()):
        totals = {k: sum(int(t[k]) for t in batch.values()) for k in METHODS}
        delta_ppr = totals["idop_rank"] - totals["ppr"]
        delta_rl = totals["idop_rank"] - totals["symmetric"]
        n = len(batch)
        # One network contributes two places. Report rates per 200 places.
        per200 = lambda x: format(100*x/n, ".9g")
        out.append(dict(zip(KEY, group)) | {
            "networks": n, "places": 2*n,
            **{k+"_hits": v for k, v in totals.items()},
            **{k: per200(v) for k, v in totals.items()},
            "vs_ppr": per200(delta_ppr), "vs_symmetric": per200(delta_rl),
            "minimum": per200(min(delta_ppr, delta_rl)),
            "min_gain_count": min(delta_ppr, delta_rl),
            "displayed": int(group[:2] in PLOTTED)
        })
    for row in out:
        peers = [x for x in out if x["regime"] == row["regime"]]
        row["rank"] = 1 + sum(x["min_gain_count"] > row["min_gain_count"] for x in peers)
        row["selected_for_repeat"] = int(row["rank"] == 1)
    out.sort(key=lambda r: (r["regime"], r["rank"], r["structure"], r["reporters"]))
    winners = [key(r) for r in out if r["selected_for_repeat"]]
    assert len(winners) == len(SOURCES), "A tied leading setting needs review."
    return out, winners


def check_s9(folder, records, out, winners):
    subset = {(key(r), r["seed"]): r for r in records if key(r)[:2] in PLOTTED}
    shown = read(folder/"S9_screen_trials.csv.gz")
    assert len(shown) == len(subset) == 1920
    for row in shown:
        assert subset.pop((key(row), row["seed"])) == row
    assert not subset
    groups = {key(r): r for r in out if r["displayed"]}
    for row in read(folder/"S9_screen.csv"):
        expected = groups.pop(key(row))
        assert all(str(expected[k]) == v for k, v in row.items()), row
    assert not groups
    frozen = json.loads((folder/"S9_selected.json").read_text(encoding="utf-8-sig"))
    assert sorted(key(x) for x in frozen) == sorted(winners)
    expected = {(k, seed) for k in winners for seed in range(210000, 212000)}
    for row in read(folder/"S9_repeat_trials.csv.gz"):
        expected.remove((key(row), int(row["seed"])))
    assert not expected
    print("The eight displayed cells match S9 exactly. Both choices and 4,000 repeat keys match.")


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s9", type=Path, help="Also compare with an extracted S9 data folder.")
    parser.add_argument("--write", type=Path, help="Export a new copy of the reconstructed summary.")
    args = parser.parse_args()
    records = read(HERE/"S9_full_screen_trials.csv.gz")
    out, winners = summarize(records)
    if args.write:
        with args.write.open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=out[0], lineterminator="\n")
            w.writeheader()
            w.writerows(out)
    expected = [{k: str(v) for k, v in row.items()} for row in out]
    assert read(HERE/"S9_full_screen.csv") == expected
    print(f"Verified {len(records):,} records across {len(out)} setting and source combinations.")
    for row in out:
        if row["selected_for_repeat"]:
            print(row["regime"], row["structure"], row["reporters"], row["minimum"])
    if args.s9:
        check_s9(args.s9, records, out, winners)


if __name__ == "__main__":
    main()
