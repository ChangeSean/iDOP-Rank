"""Run iDOP-Rank with synthetic inputs or the separate manuscript supplement."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise SystemExit(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, *args):
    subprocess.run([sys.executable, "-B", *map(str, args)], cwd=root, check=True)


def verify():
    manifest = json.loads((ROOT / "MANIFEST.sha256.json").read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        path = ROOT / name
        check(path.is_file() and digest(path) == expected, "Missing or changed file: " + name)
    provenance = json.loads((ROOT / "SOURCE_PROVENANCE.json").read_text(encoding="utf-8"))
    for name, expected in provenance["files"].items():
        check(manifest.get(name) == expected, "Source mismatch: " + name)
    print(f"Verified {len(manifest)} repository files, including {len(provenance['files'])} supplement files.", flush=True)
    return provenance


def make_output(path):
    check(not path.exists(), f"{path} exists. Choose a fresh --out directory.")
    path.mkdir(parents=True)
    return path.resolve()


def demo(out):
    out = make_output(out)
    run(ROOT, "infer.py", "--matrix", ROOT / "example/matrix.csv", "--power", "--out", out / "graph")
    run(ROOT, "nominate.py", "--edges", out / "graph/edges.csv", "--prior", ROOT / "example/prior.csv",
        "--hubs", 3, "--low", 2, "--out", out / "list")
    print("Synthetic results in", out)


def prepare(zpath, stage, info):
    # Pin the exact archive first. No script carried in the data archive is executed.
    check(zpath.is_file(), "Supply the original iDOP_supplement.zip from the manuscript.")
    check(digest(zpath) == info["sha256"], "Archive differs from the manuscript version. See SOURCE_PROVENANCE.json.")
    with ZipFile(zpath) as z:
        records = [r.split(maxsplit=1) for r in z.read("SHA256SUMS.txt").decode("utf-8-sig").splitlines() if r.strip()]
        check(len(records) == 64 and len(z.namelist()) == 65, "Unexpected manifest length.")
        for expected, name in records:
            data = z.read(name)
            check(hashlib.sha256(data).hexdigest() == expected, "Supplement file mismatch: " + name)
            if (name.startswith(("inputs/", "tables/", "example_output/", "mini/")) or
                    name == "robustness/study_trials.csv.gz"):
                dest = stage / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
    for name in info["files"]:
        if name.endswith(".py"):
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, stage / name)
    print("Verified all 64 checksums in the supplement.", flush=True)


def compare(reference, result):
    import pandas as pd
    a, b = sorted(p.name for p in reference.iterdir()), sorted(p.name for p in result.iterdir())
    check(a == b, f"Different file lists in {reference.name} and {result.name}")
    for name in a:
        left = pd.read_csv(reference / name, float_precision="round_trip", low_memory=False)
        right = pd.read_csv(result / name, float_precision="round_trip", low_memory=False)
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-10, atol=1e-12, obj=name)
    return len(a)


def reproduce(supplement, out, info):
    import pandas as pd
    with TemporaryDirectory(prefix="idop-rank-") as d:
        stage = Path(d)
        prepare(supplement.resolve(), stage, info)
        out = make_output(out)
        run(stage, "infer.py", "--matrix", "mini/abundance.csv.gz", "--power", "--out", out / "mini_graph")
        run(stage, "nominate.py", "--edges", out / "mini_graph/edges.csv", "--prior", "mini/prior.csv",
            "--hubs", 6, "--low", 2, "--out", out / "mini_list")
        picks = pd.read_csv(out / "mini_list/nominations.csv")
        check(picks.loc[picks.low, "gene"].tolist() == ["YBL017C", "YBL015W"], "Unexpected mini shortlist.")
        check(len(pd.read_csv(out / "mini_graph/edges.csv")) == 305, "Unexpected mini network.")
        run(stage, "nominate.py", "--out", out / "yeast")
        a = pd.read_csv(out / "yeast/scores.csv")
        pos = a.low_idop_rank_position
        check(pos.count() == 461 and pos[a.symbol == "PSP1"].item() == 30, "Unexpected yeast rank.")
        n = compare(stage / "example_output", out / "yeast")
        print(f"Verified {n} files for yeast. PSP1 ranked 30 of 461.", flush=True)
        run(stage, "reproduce.py", "--out", out / "tables")
        run(stage, "robustness/make_s7.py", "--out", out / "tables")
        count = compare(stage / "tables", out / "tables")
        check(count == 12, "Expected 12 result files.")
        print(f"Verified all {count} result files for Tables S1-S7. Results in {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="cmd", required=True)
    commands.add_parser("verify", help="Check local checksums and run offline tests.")
    q = commands.add_parser("demo", help="Run the synthetic example.")
    q.add_argument("--out", type=Path, default=Path("recomputed/demo"))
    r = commands.add_parser("reproduce", help="Rebuild benchmark tables using the separate manuscript archive.")
    r.add_argument("--supplement", type=Path, required=True)
    r.add_argument("--out", type=Path, default=Path("recomputed/paper"))
    args = p.parse_args()
    if args.cmd == "verify":
        verify()
        run(ROOT, "-m", "unittest", "discover", "-s", "tests", "-v")
    elif args.cmd == "demo":
        demo(args.out)
    elif args.cmd == "reproduce":
        reproduce(args.supplement, args.out, verify())


if __name__ == "__main__":
    main()
