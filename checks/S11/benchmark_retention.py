"""Time exhaustive and locally screened single-edge membership queries, serially.

Run python -B benchmark_retention.py --source PATH_TO_S2-S6 --out timing.csv
Only the original S2 measurements and graph files are required. If present,
S11_edges.csv is checked after timing. No reference result enters screening.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
from pathlib import Path
import platform
import sys
from time import perf_counter
import numpy as np
import pandas as pd
import scipy
from threadpoolctl import threadpool_limits
from retention import local_bounds

HERE = Path(__file__).resolve().parent


def prepare(source):
    """Shared setup. Load S2 and solve the intact graph once per context."""
    def read(name):
        return pd.read_csv(source / name, low_memory=False, float_precision="round_trip")

    nodes = read("S2_nodes.csv")
    arcs = {k: read(f"S2_edges_{k}.csv") for k in ("yeast", "human")}
    contexts = []
    for key, frame in nodes.groupby(["study", "context"]):
        q = frame.set_index("gene").sort_index()
        kind = "yeast" if key[0] == "Natural isolates" else "human"
        g = graph(q.index, arcs[kind])
        assert g.has_canonical_format and (g.data == 1).all()
        pool = np.flatnonzero(q.low & q.evaluable)
        p = q.p_relative.to_numpy()
        r = idop_rank(g, p)[0]
        np.testing.assert_allclose(r, q.idop_score, atol=1e-10, rtol=0)
        contexts.append((key, q.index.to_numpy(), g, p, r, pool, (len(pool)+9)//10))
    return contexts


def queries(contexts, screened):
    """Return only Boolean recipient membership, keyed by context and edge."""
    output = {}
    skipped = 0
    for key, genes, g, p, r, pool, k in contexts:
        def top(x):
            return pool[np.argsort(-x[pool], kind="stable")]

        ranked = top(r)
        entrants = np.zeros(len(r), dtype=bool)
        entrants[ranked[:k]] = True
        entrants[top(p)[:k]] = False
        t, s = g.nonzero()
        cases = np.flatnonzero(entrants[t] & (r[s] > r[t]))
        if screened:
            margins = np.full(len(r), np.nan)
            margins[entrants] = r[entrants] - r[ranked[k]]
            skip = local_bounds(p, r, s, t, margins)["local"]
        for e in cases:
            i, j = t[e], s[e]
            if screened and skip[e]:
                selected = True
                skipped += 1
            else:
                edited = g.copy()
                edited.data[e] = 0.
                edited.eliminate_zeros()
                # The original solver starts from p on every call.
                selected = bool(i in top(idop_rank(edited, p)[0])[:k])
            output[(*key, genes[i], genes[j])] = selected
    return output, skipped


def cpu_name():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def benchmark(source, out):
    metadata = dict(cpu=cpu_name(), logical_cpus=os.cpu_count(), os=platform.platform(),
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    scipy=scipy.__version__, workers=1, blas_threads=1)
    print(metadata, flush=True)
    contexts = prepare(source)
    assert len(contexts) == 19
    # Exercise both paths on the same context before the first measured pair.
    warm = contexts[:1]
    assert queries(warm, False)[0] == queries(warm, True)[0]
    print("Shared setup and untimed warm-up finished.", flush=True)
    rows = []
    reference = None
    for pair, order in enumerate(("AB", "BA", "BA", "AB"), 1):
        seconds, answers, skips = {}, {}, {}
        for mode in order:
            start = perf_counter()
            answers[mode], skips[mode] = queries(contexts, mode == "B")
            seconds[mode] = perf_counter() - start
            print(f"Pair {pair} {mode} {seconds[mode]:.6f} s", flush=True)
        assert answers["A"] == answers["B"]
        if reference is None:
            reference = answers["A"]
        assert answers["A"] == reference
        assert len(reference) == 1167 and sum(reference.values()) == 994
        assert skips == {"A": 0, "B": 979}
        a, b = seconds["A"], seconds["B"]
        rows.append(dict(pair=pair, order=order, exhaustive_seconds=a, screened_seconds=b,
                         speedup=a/b, reduction_percent=100*(1-b/a), queries=len(reference),
                         exhaustive_refits=len(reference), screened_refits=len(reference)-skips["B"],
                         certified=skips["B"], retained=sum(reference.values()),
                         exits=len(reference)-sum(reference.values()), disagreements=0, **metadata))
    archive = HERE / "S11_edges.csv"
    if archive.is_file():
        old = pd.read_csv(archive)
        expected = {(v.study, v.context, v.gene, v.source): not v.out for v in old.itertuples()}
        assert len(expected) == len(old) and expected == reference
        print("Every decision also matches S11_edges.csv.", flush=True)
    with out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(pd.DataFrame(rows).iloc[:, 2:6].median().to_string())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Folder with S2_nodes.csv and both S2 edge files")
    parser.add_argument("--out", type=Path, default=Path("timing.csv"), help="New timing CSV")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new --out path.")
    source = args.source or next((d for d in (HERE.parent/"S2-S6", HERE.parent/"Tables/S2-S6")
                                  if (d/"S2_nodes.csv").is_file()), None)
    if not source:
        parser.error("Specify --source PATH_TO_S2-S6.")
    if not (source/"ranking.py").is_file():
        sys.path.insert(0, str(HERE.parent.parent))
    else:
        sys.path.insert(0, str(source.resolve()))
    from ranking import graph, idop_rank
    with threadpool_limits(limits=1):
        benchmark(source, args.out)
