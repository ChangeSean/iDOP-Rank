"""Recount paired simulation hits and render Figure 2 in a new output directory."""
import argparse
from pathlib import Path
import gzip
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"recomputed"/"figure2")
    out=p.parse_args().out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    for f in (HERE/"simulation").iterdir():
        if f.name.endswith(".csv.gz"):
            (out/f.stem).write_bytes(gzip.decompress(f.read_bytes()))
        elif f.suffix in {".json",".npz",".csv"}:
            shutil.copyfile(f,out/f.name)
    for src in (ROOT/"checks/S1/check_S1.py",ROOT/"checks/S1/check_complementary.py",HERE/"plot.py"):
        shutil.copyfile(src,out/src.name)
        subprocess.run([sys.executable,"-B","-X","utf8",src.name],cwd=out,check=True)
    print("Rendered Figure 2 in",out)

if __name__=="__main__":
    main()
