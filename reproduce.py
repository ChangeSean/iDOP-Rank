"""Verify the Tables bundle and replay the manuscript checks from local sources."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
INDEX = "Tables/SHA256SUMS.txt"
CHECKS = (
    "S1/check_S1.py", "S1/check_table1.py", "S1/check_transfer.py", "S1/check_complementary.py",
    "S2-S6/check_real.py", "S2-S6/check_shortlist.py", "S2-S6/check_examples.py",
    "S2-S6/check_yeast_transfer.py", "S2-S6/check_empirical_complement.py", "S2-S6/check_rewires.py",
    "S7/check_S7.py", "S8/S8_check.py", "S9/check_S9.py",
)
SOURCES = {"checks/" + path: path for path in CHECKS}
SOURCES.update({name: "S2-S6/" + name for name in ("ranking.py", "initial_score.py")})
SOURCES.update({"checks/S8/" + name: "S8/" + name for name in
                ("assess.py", "joint.py", "experiment.py", "generator.py", "ranking.py")})


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(data):
    hashes = {}
    for line in data.decode("utf-8-sig").splitlines():
        checksum, name = line.split(maxsplit=1)
        require(re.fullmatch("[0-9a-f]{64}", checksum), "Invalid checksum for " + name)
        require(re.fullmatch(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*", name)
                and all(not part.endswith(".") for part in name.split("/")), "Invalid path " + name)
        require(name not in hashes, "Duplicate entry " + name)
        hashes[name] = checksum
    require(len({n.casefold() for n in hashes}) == len(hashes), "Case collision in paths")
    return hashes


def pin(tables):
    """Maintainer operation on a trusted, reviewed local source tree only."""
    index = (tables / "SHA256SUMS.txt").read_bytes()
    hashes = records(index)
    actual = {f.relative_to(tables).as_posix() for f in tables.rglob("*") if f.is_file()}
    require(actual == set(hashes) | {"SHA256SUMS.txt"}, "Update SHA256SUMS.txt before pinning")
    for name, expected in hashes.items():
        require(digest((tables / name).read_bytes()) == expected, "Source mismatch: " + name)
    files = {dest: hashes[src] for dest, src in SOURCES.items()}
    for dest, src in SOURCES.items():
        target = ROOT / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((tables / src).read_bytes())
    info = {"source": "iDOP-Rank_Supplementary_Data.zip", "manifest": INDEX,
            "sha256": digest(index), "entries": len(hashes), "files": files}
    (ROOT / "SOURCE_PROVENANCE.json").write_text(
        json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Pinned {len(hashes)} files and synchronized {len(files)} sources. SHA256 {digest(index)}")


def stage_tables(supplement, stage, info):
    """Verify all table files. Only data files are staged from the archive."""
    with ZipFile(supplement) as archive:
        names = [item.filename for item in archive.infolist()
                 if not item.is_dir() and item.filename.startswith("Tables/")]
        require(names.count(INDEX) == 1, "Missing or duplicate " + INDEX)
        index = archive.read(INDEX)
        require(digest(index) == info["sha256"], "Wrong Tables release. See SOURCE_PROVENANCE.json.")
        hashes = records(index)
        require(len(hashes) == info["entries"] and len(names) == len(hashes) + 1
                and set(names) == {INDEX} | {"Tables/" + n for n in hashes}, "Unexpected Tables members")
        for name, checksum in hashes.items():
            data = archive.read("Tables/" + name)
            require(digest(data) == checksum, "Supplement mismatch: " + name)
            if name.endswith((".csv", ".csv.gz", ".json", ".npz")):
                dest = stage / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
    return hashes


def reproduce(supplement, out, info, full_rewires=False):
    require(not out.exists(), f"{out} exists. Choose a fresh --out directory.")
    with TemporaryDirectory(prefix="idop-rank-") as tmp:
        stage = Path(tmp)
        hashes = stage_tables(supplement, stage, info)
        for local, relative in SOURCES.items():
            data = (ROOT / local).read_bytes()
            require(digest(data) == hashes[relative] == info["files"][local], "Changed source " + local)
            (stage / relative).write_bytes(data)
        out.mkdir(parents=True)
        report = {"manifest_sha256": info["sha256"], "verified_files": len(hashes),
                  "rewires": "full" if full_rewires else "quick", "checks": []}
        for name in CHECKS:
            args = []
            if name.endswith("check_rewires.py") and not full_rewires:
                args = ["--quick"]
            elif name.endswith("S8_check.py"):
                args = ["--inputs", "--stats"]
            script = stage / name
            log = out / (script.stem + ".log")
            print("Running", name, *args, flush=True)
            with log.open("wb") as stream:
                result = subprocess.run([sys.executable, "-B", "-E", "-X", "utf8", script.name, *args],
                                        cwd=script.parent, stdout=stream, stderr=subprocess.STDOUT)
            report["checks"].append({"script": name, "args": args, "log": log.name,
                                     "exit_code": result.returncode})
            (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            require(result.returncode == 0, f"{name} failed. See {log}")
        print(f"Passed {len(CHECKS)} checks. Results in {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pin a reviewed local Tables release for repository maintainers.")
    parser.add_argument("--pin-tables", type=Path, required=True)
    pin(parser.parse_args().pin_tables)
