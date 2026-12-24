"""Run iDOP-Rank with synthetic inputs or the separate manuscript supplement."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from reproduce import reproduce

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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="cmd", required=True)
    commands.add_parser("verify", help="Check local checksums and run offline tests.")
    q = commands.add_parser("demo", help="Run the synthetic example.")
    q.add_argument("--out", type=Path, default=Path("recomputed/demo"))
    r = commands.add_parser("reproduce", help="Verify and recompute manuscript checks for Tables S1-S9.")
    r.add_argument("--supplement", type=Path, required=True)
    r.add_argument("--out", type=Path, default=Path("recomputed/paper"))
    r.add_argument("--full-rewires", action="store_true", help="Run all S6 rewires instead of the short diagnostic.")
    args = p.parse_args()
    if args.cmd == "verify":
        verify()
        run(ROOT, "-m", "unittest", "discover", "-s", "tests", "-v")
    elif args.cmd == "demo":
        demo(args.out)
    elif args.cmd == "reproduce":
        reproduce(args.supplement, args.out, verify(), args.full_rewires)


if __name__ == "__main__":
    main()
