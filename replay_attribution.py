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
        "certified_retained": int(read("margins").certified_retained.sum()),
    }
    expected = dict(entrants=248, single_input=25, single_input_exits=2,
                    multiple_inputs=213, multiple_input_exits=68, leading_edge_exits=70,
                    fixed_ratio=181, adaptive_ratio=182, residual_bound=205,
                    largest_drop_after_refit=213, certified_retained=629)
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
        commands = [("check_S11.py", "--write", "--workers", str(workers)),
                    ("margins.py", "--write"), ("certify_top.py", "--write")]
        for script, *_ in commands:
            shutil.copyfile(ROOT / "checks/S11" / script, s11 / script)
        jobs = [(s11 / script, args) for script, *args in commands]
        if smoke_test:
            tool = ROOT / "EdgeTool"
            require((tool / "ranking.py").read_bytes() == solver, "EdgeTool solver mismatch.")
            jobs.append((tool / "smoke_test.py", ["--tables", str(stage)]))

        out.mkdir(parents=True)
        report = {"manifest_sha256": info["sha256"], "verified_files": len(hashes),
                  "workers": workers, "checks": []}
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
        report["outputs"] = {}
        for name in ("entrants", "edges", "checks", "summary", "margins", "top_candidates", "top_edges"):
            path = s11 / f"S11_{name}.csv"
            shutil.copyfile(path, out / path.name)
            report["outputs"][path.name] = digest(path.read_bytes())
        (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("Removing the leading edge displaced 68/213 with multiple inputs and 2/25 with one input, 70 in total.")
        print("Largest-drop checks passed for 181 fixed, 182 adaptive, 205 residual and 213 full refits.")
        print("Verified seven S11 tables in", out.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement", type=Path, required=True, help="Supplementary Data ZIP")
    parser.add_argument("--out", type=Path, default=Path("recomputed/attribution"),
                        help="Fresh directory for seven CSV files, logs and verification.json")
    parser.add_argument("--workers", type=int, default=4, help="Parallel context workers")
    parser.add_argument("--smoke-test", action="store_true", help="Also check EdgeTool against S2 and S5")
    options = parser.parse_args()
    replay(options.supplement, options.out, options.workers, options.smoke_test)
