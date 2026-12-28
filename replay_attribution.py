"""Rebuild Table S11 from the verified S1-S9 data and local repository code.

python -B replay_attribution.py --supplement iDOP-Rank_Supplementary_Data.zip --smoke-test
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

from reproduce import ROOT, digest, require, stage_tables


def verify_counts(folder):
    """Separate shortlist exits from certificates for the largest score drop."""
    keys = ["study", "context", "gene"]

    def read(name):
        return pd.read_csv(folder / f"S11_{name}.csv", float_precision="round_trip")

    entrants = read("entrants").set_index(keys)
    single = entrants[entrants.n_positive == 1]
    multi = entrants[entrants.n_positive >= 2]
    cert = read("top_candidates").set_index(keys)
    require(entrants.index.is_unique and cert.index.is_unique, "Duplicate entrant records")
    bounds = read("top_edges")
    require(set(multi.index) == set(cert.index), "Different entrants in refits and certificates")
    cert = cert.loc[multi.index]
    require((cert.source == multi.top_source).all(), "Different leading edges")
    require((cert.active_inputs == multi.n_positive).all(), "Different active input counts")

    # Apply the same numerical allowance as certify_top.py to the two largest flows.
    flow = bounds.pivot(index=keys, columns="order", values="flow").loc[multi.index]
    error = 2 * 0.1 * bounds.groupby(keys).base_error.max().loc[multi.index]
    leading, second = flow[1] - error, flow[2] + error
    fixed = leading > 1.1175 * second
    adaptive = leading > cert.threshold * second
    require((adaptive == cert.flow_only).all(), "Transfer ratio check disagrees")
    require((~fixed | adaptive).all() and (~adaptive | cert.residual_bound).all(),
            "Certificate sets are inconsistent")
    edge_keys = keys + ["source"]
    local = read("local").set_index(edge_keys)
    edges = read("edges").set_index(edge_keys)
    require(local.index.is_unique and edges.index.is_unique, "Duplicate deletion queries")
    require(local.index.sort_values().equals(edges.index.sort_values()), "Different deletion queries")
    edges = edges.loc[local.index]
    require(not (local.local & edges.out).any(), "Local certificate failed")
    require(not ((local.original & ~local.count_only) | (local.count_only & ~local.local)).any(),
            "Retention certificate sets are inconsistent")
    require((edges.score_drop <= local.drop_bound + 1e-9).all(), "Drop bound failed")
    require(local.original.equals(read("margins").set_index(edge_keys).loc[local.index, "certified_retained"]),
            "Twice-flow checks disagree")
    # Compare the largest source input with the largest directed transfer.
    group = local.loc[local.active >= 2].groupby(level=keys)
    by_input = edges.loc[group.source_input.idxmax().tolist()]
    by_flow = edges.loc[group.flow0.idxmax().tolist()]
    audit = pd.read_csv(folder / "switch_audit.csv", float_precision="round_trip")
    audit = audit.rename(columns={"ctx": "context", "gene": "symbol",
                                  "gene_id": "gene", "source_id": "source"}).set_index(edge_keys)
    require(audit.index.is_unique and audit.index.sort_values().equals(edges.index.sort_values()),
            "Switch audit has different deletion queries")
    audit = audit.loc[edges.index]
    require(audit["rank"].equals(edges.deleted_rank) and audit.exit.equals(edges.out)
            and audit.quota.equals(edges.quota) and audit.original_rank.equals(edges["rank"])
            and audit.local.equals(local.local), "Switch audit disagrees with the refits or local screen")
    rank_diff = audit.sm != audit["rank"]
    membership_diff = (audit.sm > audit.quota) != edges.out
    require(rank_diff.equals(audit.rankmiss) and membership_diff.equals(audit.exitmiss),
            "Incorrect fixed-set comparison flags")
    require((audit.on + audit.off == audit.nclear).all() and audit.clear.equals(audit.nclear > 0),
            "Incorrect one-way edge switch counts")
    require(not (rank_diff & ~audit.clear).any(), "Rank mismatch without a one-way switch")
    cutoff_cases = audit.loc[membership_diff]
    expected_cases = {("ProCan", "Breast", "NAPG", "GGCT"): (80, "NAPA"),
                      ("ProCan", "CNS/Brain", "SET", "VIM"): (75, "ATP6AP1|BPNT1")}
    require(set(cutoff_cases.index) == set(expected_cases), "Unexpected membership differences")
    for key, (original, inputs) in expected_cases.items():
        row = cutoff_cases.loc[key]
        require((row.original_rank, row.sm, row["rank"], row.quota, row.activated_inputs)
                == (original, 94, 93, 93, inputs) and not row.local, f"Unexpected cutoff case {key}")
    counts = {
        "entrants": len(entrants),
        "single_input": len(single),
        "single_input_exits": int(single.top_out.sum()),
        "multiple_inputs": len(multi),
        "multiple_input_exits": int(multi.top_out.sum()),
        "leading_edge_exits": int(entrants.top_out.sum()),
        "fixed_ratio": int(fixed.sum()),
        "adaptive_ratio": int(adaptive.sum()),
        "residual_bound": int(cert.residual_bound.sum()),
        "largest_drop_after_refit": int((multi.top_source == multi.max_drop_source).sum()),
        "single_edge_queries": len(local),
        "single_edge_retentions": int((~edges.out).sum()),
        "single_edge_exits": int(edges.out.sum()),
        "certified_retained": int(local.original.sum()),
        "count_only_retained": int(local.count_only.sum()),
        "local_retained": int(local.local.sum()),
        "local_unresolved": int((~local.local).sum()),
        "unresolved_retained": int((~local.local & ~edges.out).sum()),
        "input_largest_drop": int(by_input.is_max_drop.sum()),
        "input_exits": int(by_input.out.sum()),
        "flow_largest_drop": int(by_flow.is_max_drop.sum()),
        "flow_exits": int(by_flow.out.sum()),
        "one_way_switch_queries": int(audit.clear.sum()),
        "yeast_switch_queries": int(audit.loc["Natural isolates", "clear"].sum()),
        "procan_switch_queries": int(audit.loc["ProCan", "clear"].sum()),
        "certified_with_switch": int((audit.clear & audit.local).sum()),
        "fixed_set_rank_differences": int(rank_diff.sum()),
        "fixed_set_membership_differences": int(membership_diff.sum()),
    }
    expected = dict(entrants=248, single_input=25, single_input_exits=2,
                    multiple_inputs=213, multiple_input_exits=68, leading_edge_exits=70,
                    fixed_ratio=181, adaptive_ratio=182, residual_bound=205,
                    largest_drop_after_refit=213, single_edge_queries=1167,
                    single_edge_retentions=994, single_edge_exits=173,
                    certified_retained=629, count_only_retained=880, local_retained=979,
                    local_unresolved=188, unresolved_retained=15,
                    input_largest_drop=160, input_exits=62, flow_largest_drop=213, flow_exits=68,
                    one_way_switch_queries=464, yeast_switch_queries=16, procan_switch_queries=448,
                    certified_with_switch=338, fixed_set_rank_differences=30,
                    fixed_set_membership_differences=2)
    require(counts == expected, f"Unexpected S11 totals {counts}")
    return counts


def replay(supplement, out, workers, smoke_test):
    require(workers > 0, "--workers must be positive.")
    require(not out.exists(), f"{out} exists. Choose a fresh --out directory.")
    info = json.loads((ROOT / "SOURCE_PROVENANCE.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="idop-attribution-") as tmp:
        stage = Path(tmp)
        # stage_tables verifies all original Tables entries and copies only data.
        # Ignore all archived scripts, S11 outputs and optional top-level extras.
        hashes = stage_tables(supplement, stage, info)
        solver = (ROOT / "ranking.py").read_bytes()
        require(digest(solver) == hashes["S2-S6/ranking.py"] == info["files"]["ranking.py"],
                "Repository ranking.py differs from the original solver.")
        (stage / "S2-S6/ranking.py").write_bytes(solver)
        s11 = stage / "S11"
        s11.mkdir()
        helper = ROOT / "checks/S11/retention.py"
        require(helper.read_bytes() == (ROOT / "EdgeTool/retention.py").read_bytes(),
                "The S11 and EdgeTool retention modules differ.")
        shutil.copyfile(helper, s11 / helper.name)
        commands = [("check_S11.py", "--write", "--workers", str(workers)),
                    ("margins.py", "--write"), ("certify_top.py", "--write"),
                    ("check_attribution.py", "--write"), ("check_switches.py", "--write")]
        for script, *_ in commands:
            shutil.copyfile(ROOT / "checks/S11" / script, s11 / script)
        jobs = [(s11 / script, args) for script, *args in commands]
        if smoke_test:
            tool = ROOT / "EdgeTool"
            require((tool / "ranking.py").read_bytes() == solver, "EdgeTool solver mismatch.")
            jobs.append((tool / "smoke_test.py", ["--tables", str(stage)]))

        out.mkdir(parents=True)
        report = {"manifest_sha256": info["sha256"], "verified_files": len(hashes),
                  "workers": workers, "retention_sha256": digest(helper.read_bytes()), "checks": []}
        for script, args in jobs:
            log = out / (script.stem + ".log")
            print("Running", script.name, flush=True)
            with log.open("wb") as stream:
                result = subprocess.run([sys.executable, "-B", "-E", "-X", "utf8", script.name, *args],
                                        cwd=script.parent, stdout=stream, stderr=subprocess.STDOUT)
            require(result.returncode == 0, f"{script.name} failed. See {log}")
            report["checks"].append({"script": script.name, "sha256": digest(script.read_bytes()),
                                     "log": log.name, "exit_code": result.returncode})

        report["counts"] = verify_counts(s11)
        audit = pd.read_csv(s11 / "switch_audit.csv")
        fields = ["study", "ctx", "source_id", "gene_id", "original_rank", "sm", "rank",
                  "quota", "activated_inputs", "local"]
        report["membership_differences"] = audit.loc[audit.exitmiss, fields].to_dict("records")
        report["outputs"] = {}
        tables = ["entrants", "edges", "checks", "summary", "margins", "top_candidates", "top_edges", "local"]
        for filename in [f"S11_{name}.csv" for name in tables] + ["switch_audit.csv"]:
            path = s11 / filename
            shutil.copyfile(path, out / path.name)
            report["outputs"][path.name] = digest(path.read_bytes())
        (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("Removing the leading edge displaced 68/213 with multiple inputs and 2/25 with one input, 70 in total.")
        print("Largest-drop checks passed for 181 fixed, 182 adaptive, 205 residual and 213 full refits.")
        print("Local bounds certified 979 of 994 retentions. The other 188 queries gave 15 retentions and 173 exits.")
        print("464 one-way switch cases included 338 certified retentions.")
        print("Fixed-set updates differed on 30 ranks and two memberships: NAPG and SET, 94th vs 93rd.")
        print("Verified nine S11 tables in", out.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement", type=Path, required=True, help="Supplementary Data ZIP")
    parser.add_argument("--out", type=Path, default=Path("recomputed/attribution"),
                        help="Fresh directory for nine CSV files, logs and verification.json")
    parser.add_argument("--workers", type=int, default=4, help="Parallel context workers")
    parser.add_argument("--smoke-test", action="store_true", help="Also check EdgeTool against S2 and S5")
    options = parser.parse_args()
    replay(options.supplement, options.out, options.workers, options.smoke_test)
