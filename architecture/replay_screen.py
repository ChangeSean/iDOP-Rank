"""Regenerate the full screen from seeds and compare to the saved trial records."""

import argparse
import csv
import gzip
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Order determines the original stream IDs 0–8.
SHAPES = {
    "random": None, "reciprocal": None, "modular": None,
    "fan_out": None, "fan_in": None, "layers": [20] * 4,
    "widen": [12, 16, 22, 30], "narrow": [30, 22, 16, 12],
    "neck": [24, 12, 20, 24],
}


def init(s9):
    sys.path.insert(0, str(s9))
    global s
    import structures as s
    s.init()


def model(seed, shape, placement):
    np = s.np
    streams = np.random.SeedSequence([114143, seed, list(SHAPES).index(shape)])
    rng, e, f, c = map(np.random.default_rng, streams.spawn(4))
    labels = rng.permutation(80)
    a = np.zeros((80, 80), bool)
    weights = np.ones_like(a, dtype=float)
    sizes = SHAPES[shape]
    if sizes:
        levels = np.repeat(np.arange(4), sizes)[labels]
        weights = (levels[:, None] == levels[None, :] + 1).astype(float)
        for j in range(1, 4):
            ids = np.flatnonzero(levels == j)
            a[ids, rng.choice(np.flatnonzero(levels == j-1), len(ids))] = True
    else:
        a[labels, np.roll(labels, 1)] = True
        if shape == "reciprocal":
            a = a | a.T
            ii, jj = np.nonzero(np.triu(~a, k=1))
            subset = rng.choice(len(ii), 40, replace=False)
            a[ii[subset], jj[subset]] = True
            a = a | a.T
        elif shape == "modular":
            groups = rng.permutation(np.repeat(np.arange(4), 20))
            weights[groups[:, None] == groups[None, :]] = 5
        elif shape == "fan_in":
            weights[labels[:8], :] = 10
        elif shape == "fan_out":
            weights[:, labels[:8]] = 10
    if a.sum() < 240:
        weights[a] = 0
        np.fill_diagonal(weights, 0)
        choice = rng.choice(a.size, 240-int(a.sum()), replace=False,
                            p=weights.ravel()/weights.sum())
        a.ravel()[choice] = True
    assert a.sum() == 240 and not a.diagonal().any()
    w = a*rng.uniform(.35, 1.2, a.shape)*np.where(rng.random(a.shape) < .3, -1., 1.)
    w *= 2.8/np.maximum(1e-20, abs(w).sum(1, keepdims=True))
    bias = e.normal(-.65, .45, 80)
    choices = np.flatnonzero(levels == 3) if placement == "terminal" else 80
    rep = np.sort(e.choice(choices, 8, replace=False))
    can = ~np.isin(np.arange(80), rep)
    pulse = np.zeros(80)
    pulse[e.choice(np.flatnonzero(can), 10, replace=False)] = (
        e.uniform(1.3, 2.3, 10)*np.where(e.random(10) < .2, -1., 1.)
    )
    X, _ = s.measured(s.draw(f, w, bias, pulse, 120), 1.)
    Y, g = s.measured(s.draw(c, w, bias, pulse, 48), 1.)
    return w, bias, pulse, rep, can, X, s.initial_score(Y, g)


def trial(job):
    seed, shape, placement = job
    w, bias, pulse, rep, can, X, p = model(seed, shape, placement)
    hits = s.targets(w, bias, pulse, rep, can)
    rows = []
    for regime, graph in [("supplied", w != 0), ("inferred", s.infer(X))]:
        pool = s.eligible_pool(graph, can)
        scores = s.scores(s.csr_matrix(graph.astype(float)), p)[0]
        selected = {k: s.choose(scores[k], pool) for k in s.PRIMARY}
        row = dict(seed=seed, structure=shape, reporters=placement, regime=regime,
                   **s.outcomes(hits, selected))
        rows.append({k: str(v) for k, v in row.items()})
    return rows


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable checks.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s9", type=Path, required=True, help="Directory containing S9 structures.py")
    ap.add_argument("--workers", type=int, default=1, help="Parallel processes, default 1")
    ap.add_argument("--seeds", type=int, default=240, help="First 1 to 240 seeds per setting, default 240")
    args = ap.parse_args()
    if not 1 <= args.seeds <= 240 or args.workers < 1:
        ap.error("Use 1 to 240 seeds and a positive worker count.")
    s9 = args.s9.resolve()
    if not (s9/"structures.py").is_file():
        ap.error(f"Missing structures.py in {s9}")
    with gzip.open(HERE/"S9_full_screen_trials.csv.gz", "rt", encoding="utf-8", newline="") as fp:
        records = {(int(r["seed"]), r["structure"], r["reporters"], r["regime"]): r
                   for r in csv.DictReader(fp)}
    jobs = [(200000+i, shape, place) for shape, sizes in SHAPES.items()
            for place in (["any", "terminal"] if sizes else ["any"]) for i in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init, initargs=(s9,)) as pool:
        for i, (job, rows) in enumerate(zip(jobs, pool.map(trial, jobs, chunksize=4)), 1):
            for row in rows:
                baseline = records[(*job, row["regime"])]
                assert row == baseline, (job, row, baseline)
            if i % args.seeds == 0:
                print(f"Verified {job[1]} / {job[2]} on both graph sources.", flush=True)
    assert i == len(jobs) == 13 * args.seeds
    print(f"Verified {2*i} regenerated trial records.")


if __name__ == "__main__":
    main()
