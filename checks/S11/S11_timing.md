# Time to decide whether each recipient stays on the shortlist

## Task

Each query removes one positive incoming edge from the original graph and asks whether the recipient remains in the top k. The eligible pool, numerical input, quota and gene identifier tie rule stay fixed. Queries restore the original graph before each deletion. The returned value is a Boolean for the recipient. Exact scores after deletion, exact ranks and the identities of other candidates on a revised list are separate outputs that need a refit.

The 19 contexts comprise yeast and 18 ProCan lineages. The unit of comparison is a study, context, recipient and source. The 1,167 queries consist of 36 yeast and 1,131 human single-edge deletions. The two procedures receive the same original scores and directed graphs.

## Results

Both procedures matched all 1,167 archived decisions in each run. Exhaustive refitting gave 994 retentions and 173 exits. The local bound certified 979 retentions. The remaining 188 refits resolved 15 retentions and 173 exits.

| Pair | Run order | Exhaustive A (s) | Screened B (s) | A/B |
| --- | --- | --- | --- | --- |
| 1 | AB | 43.201174 | 7.037692 | 6.14 |
| 2 | BA | 45.204414 | 8.136877 | 5.56 |
| 3 | BA | 44.239811 | 8.415846 | 5.26 |
| 4 | AB | 46.076714 | 7.193786 | 6.41 |
| Median | | 44.722113 | 7.665331 | 5.85 |

The median within-pair reduction in elapsed time was 82.85%. `S11_timing.csv` gives the original unrounded readings. Each run used the same queries on the same machine.

## Timed procedures

- **A, exhaustive.** Identify entrants and their positive incoming edges. For each query, copy the graph, remove the edge, run the original `ranking.idop_rank` from the initial vector p, rank the fixed pool and record the recipient's membership.
- **B, local screen.** Identify entrants and edges in the same way. Compute the margins and the local bounds from the intact fit. Record retention for every certified case. Run the same graph copy, deletion, solver and selection steps as A for every other case.

Both times include identifying the queries and constructing the complete keyed set of membership decisions. B includes all local screening work. Shared setup reads S2, assembles the graphs and pools, solves the 19 original fits and checks their scores before timing. A warm-up runs both procedures on the first context. No deletion starts from a previous solution. The program reads no archived deletion outcomes during setup, screening or refitting. After timing, it compares the decisions with `S11_edges.csv` if present.

Four paired runs use AB, BA, BA, AB order. Each procedure therefore runs first twice and second twice. Each elapsed time is a difference of two Python `time.perf_counter()` readings in seconds. The CSV gives each pair's speedup as A/B and its percentage reduction in elapsed time as 100 × (1 − B/A). Median elapsed times and median within-pair ratios are calculated separately. File output and equality checks between procedures fall outside the timer. The solver's internal numerical checks run in both procedures.

## Reproduction

Run from the S11 directory using the versions listed in `S8/requirements.txt`. The script uses one Python process, with the numerical thread pools limited to one thread. The recorded environment was Windows 11 build 26300 on a 13th Gen Intel Core i5-13400 with 16 logical processors, Python 3.13.1, NumPy 2.5.0, pandas 3.0.3, SciPy 1.18.0 and threadpoolctl 3.6.0. These are wall times on this machine. They cover the membership queries following the original fits.

~~~sh
python -B -E -X utf8 benchmark_retention.py --out timing.csv
~~~

Use a fresh output path. The script recognizes `S2-S6/` beside `S11/` or under a sibling `Tables/` directory. Alternatively pass `--source path/to/S2-S6`. It uses `S2_nodes.csv`, `S2_edges_yeast.csv`, `S2_edges_human.csv` and the original `ranking.py`. The solver's SHA-256 digest in this run was `9f786621d540154bec3bf5e4fee5e61dbc963a72916275e63d60f79204636d70`.
