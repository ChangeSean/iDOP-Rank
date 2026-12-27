"""Offline checks for the five-node example and, optionally, released S2/S5 cases."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from edge_tool import analyze

HERE = Path(__file__).resolve().parent


def frame(path):
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


def synthetic(work):
    example = HERE / "example"
    output = work / "results"
    subprocess.run([sys.executable, "-B", HERE / "edge_tool.py", "--nodes", example / "nodes.csv",
                    "--edges", example / "edges.csv", "--quota", "2", "--out", output], check=True)
    info = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    nodes = frame(output / "nodes.csv").set_index("gene")
    edges = frame(output / "edges.csv").set_index(["source", "target"])
    cuts = frame(output / "deletions.csv")
    assert info["entrants"] == info["targets"] == ["E"]
    assert abs(info["total_score_residual"]) < 1e-9
    assert info["max_abs_node_residual"] < 1e-9
    assert nodes.at["E", "rank"] == 2 and nodes.at["D", "status"] == "exited"
    assert nodes.at["E", "passed"] == nodes.at["D", "passed_by"] == 1
    assert nodes.loc[["A", "B"], "rank"].isna().all()
    # The active sources at equilibrium satisfy f_jE = (p_j - r_E)/11.
    expected = (11 * 4.2 + 12 + 8) / 13
    np.testing.assert_allclose(nodes.at["E", "score"], expected, atol=1e-9, rtol=0)
    for gene in "AB":
        np.testing.assert_allclose(edges.at[(gene, "E"), "flow"], (nodes.at[gene, "p"] - expected) / 11,
                                   atol=1e-9, rtol=0)
    assert len(edges) == 4 and edges.active.sum() == 2
    assert not edges.at[("D", "E"), "active"] and not edges.at[("E", "B"), "active"]
    assert len(cuts) == 4 and cuts.lost_nomination.all() and cuts.rank_after.eq(3).all()
    assert not cuts.loc[cuts.scenario == "single_active", "certified_retained"].any()
    active = cuts[cuts.scenario == "joint_active"].iloc[0]
    all_in = cuts[cuts.scenario == "all_incoming"].iloc[0]
    assert active.newly_active_edges == 1 and all_in.newly_active_edges == 0
    np.testing.assert_allclose([active.score_after, all_in.score_after], [(11 * 4.2 + 5) / 12, 4.2],
                               atol=1e-9, rtol=0)
    nodes_path, edges_path = work / "nodes.csv", work / "edges.csv"
    nodes_path.write_text("gene,p,eligible\nZ,0,1\nB,2,1\nA,3,0\n", encoding="utf-8")
    edges_path.write_text("source,target\nA,B\n", encoding="utf-8")
    case = analyze(nodes_path, edges_path, 1, work / "margin", ["B", "Z"])
    assert not case["entrants"] and case["certified_retained"] == 1
    assert case["targets_without_incoming_edges"] == ["Z"]
    row = frame(work / "margin/deletions.csv").iloc[0]
    assert row.certified_retained and row.selected_after
    np.testing.assert_allclose(row.baseline_margin, 2 + 1/12, atol=1e-9, rtol=0)
    # Quota covers the entire pool. The retention margin is undefined.
    analyze(nodes_path, edges_path, 2, work / "full", ["B"])
    assert frame(work / "full/deletions.csv").baseline_margin.isna().all()
    # A margin of 0.1233 clears the local limit, but is below twice the flow.
    nodes_path.write_text("gene,p,eligible\nZ,1.96,1\nB,2,1\nA,3,0\n", encoding="utf-8")
    subprocess.run([sys.executable, "-B", HERE / "edge_tool.py", "--nodes", nodes_path,
                    "--edges", edges_path, "--quota", "1", "--target", "B", "--retention-only",
                    "--out", work / "skip"], check=True)
    fast = frame(work / "skip/deletions.csv")
    assert len(fast) == 1 and fast.local_certified_retained.all() and fast.selected_after.all()
    assert not fast.refit_performed.any() and not fast.certified_retained.any()
    assert fast[["rank_after", "rank_loss", "score_after", "score_change", "received_after",
                 "sent_after", "active_edges_after", "newly_active_edges", "total_score_residual"]].isna().all().all()
    fast_info = json.loads((work / "skip/summary.json").read_text(encoding="utf-8"))
    assert fast_info["skipped_refits"] == 1 and fast_info["deletion_solves"] == 0
    forced = analyze(example / "nodes.csv", example / "edges.csv", 2, work / "forced",
                     retention_only=True)
    assert forced["deletion_solves"] == 2 and forced["skipped_refits"] == 0
    forced_rows = frame(work / "forced/deletions.csv")
    assert len(forced_rows) == 2 and forced_rows.refit_performed.all()
    assert forced_rows.rank_after.eq(3).all() and forced_rows.lost_nomination.all()
    nodes_path.write_text("gene,p,eligible\nZ,1,1\nA,1,1\n", encoding="utf-8")
    edges_path.write_text("source,target\n", encoding="utf-8")
    tied = analyze(nodes_path, edges_path, 1, work / "ties")
    assert tied["deletion_solves"] == 0 and frame(work / "ties/deletions.csv").empty
    assert frame(work / "ties/nodes.csv").iloc[0]["gene"] == "A"
    assert frame(work / "ties/nodes.csv").iloc[0]["rank"] == 1
    print("Synthetic example, retention criterion, full quota, ties and empty graph passed.", flush=True)


def released(folder, work):
    path = folder if (folder / "S2_nodes.csv").is_file() else folder / "S2-S6"
    all_nodes = frame(path / "S2_nodes.csv")
    removals = frame(path / "S5_edge_removal.csv")
    saved = frame(path / "S5_fixed_input.csv")
    for context, gene in [("Skin", "TSG101"), ("Head and Neck", "CRKL")]:
        subset = all_nodes[(all_nodes.study == "ProCan") & (all_nodes.context == context)].copy()
        inputs = subset[["gene", "p_relative"]].rename(columns={"p_relative": "p"})
        inputs["eligible"] = subset.low & subset.evaluable
        nodefile = work / (gene + ".csv")
        inputs.to_csv(nodefile, index=False)
        out = work / gene
        summary = analyze(nodefile, path / "S2_edges_human.csv", 93, out, [gene])
        assert gene in summary["entrants"]
        result = frame(out / "nodes.csv").set_index("gene").sort_index()
        reference = subset.set_index("gene").sort_index()
        assert summary["nodes"] == 1822 and summary["eligible"] == 927
        np.testing.assert_array_equal(result.index, reference.index)
        for observed, old in [("score", "idop_score"), ("received", "received"), ("sent", "sent")]:
            np.testing.assert_allclose(result[observed], reference[old], rtol=0, atol=1e-9)
        for observed, old in [("input_rank", "relative_input_rank"), ("rank", "idop_rank_position")]:
            np.testing.assert_array_equal(result[observed], reference[old])
        matched = saved[(saved.context == context) & (saved.study == "ProCan")].set_index("gene")
        for col in ("status", "passed", "passed_by"):
            np.testing.assert_array_equal(result.loc[matched.index, col], matched[col])
        cuts = frame(out / "deletions.csv")
        single = cuts[cuts.scenario == "single_active"].set_index("source")
        assert len(single) == result.at[gene, "active_in"]
        assert all(single.loc[single.certified_retained.eq(True), "selected_after"])
        quick = work / (gene + "-retention")
        counts = analyze(nodefile, path / "S2_edges_human.csv", 93, quick, [gene], retention_only=True)
        audit = frame(quick / "deletions.csv").set_index("source")
        assert counts["deletion_solves"] + counts["skipped_refits"] == len(single)
        assert audit.selected_after.equals(single.selected_after)
        assert audit.rank_after.isna().equals(audit.local_certified_retained)
        rerun = audit.refit_performed
        np.testing.assert_array_equal(audit.loc[rerun, "rank_after"], single.loc[rerun, "rank_after"])
        if gene == "TSG101":
            observed = removals[(removals.gene == gene) & (removals.removed_count == 1)]
            assert set(observed.removed_sources) == {"ANXA5", "MAPK1"}
            for row in observed.itertuples():
                test = single.loc[row.removed_sources]
                assert test.rank_after == row.rank
                np.testing.assert_allclose([test.score_after, test.share_of_baseline_inflow],
                                           [row.score, row.share_of_baseline_inflow], atol=1e-9, rtol=0)
        print(f"{context} / {gene}: all 1,822 node balances and 927 pool ranks match S2. "
              f"Rank {result.at[gene, 'input_rank']:.0f} to {result.at[gene, 'rank']:.0f}. "
              f"Single deletions {len(single)}, certified {summary['certified_retained']}.", flush=True)
        print(cuts[["scenario", "source", "rank_after", "certified_retained"]].to_string(index=False))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O for these tests.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, help="Optional path to Tables or its S2-S6 folder")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="edge-test-") as temp:
        workspace = Path(temp)
        synthetic(workspace)
        if args.tables:
            released(args.tables, workspace)
