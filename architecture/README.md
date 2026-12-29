# Selection of network settings for Figure 6

This folder extends Table S9 with all 13 combinations of network structure and reporter placement from the exploratory screen. It records how one setting for each graph source entered the independent repeat. Four settings appear in Figure 6a.

## Files and checks

- `S9_full_screen_trials.csv.gz` contains 6,240 original screening records. Each of 13 settings has 240 seeds and two graph sources. The file retains the same 11 fields as the four-setting extract in Table S9.
- `S9_full_screen.csv` summarizes the 26 combinations of setting and graph source and records the two selection decisions.
- `check_screen.py` uses only Python 3.10 or later and its standard library. It recounts hits from the saved node IDs, recalculates scores and ranks, and verifies the summary. The optional `--s9` check compares the entire four-setting extract, the two selected combinations and the 4,000 independent repeat keys with Table S9.
- `replay_screen.py` rebuilds the networks and reruns the knockout and ranking calculations using the same measurement, inference and ranking routines as Table S9. It checks target IDs, both ordered nominations and hit counts for all three methods against the original records.

Run these commands from this folder. For the optional checks, replace `PATH_TO_S9` with the extracted directory containing `S9_screen.csv`, `S9_selected.json` and `structures.py`. The full replay uses the dependencies listed in that directory.

```sh
python -B check_screen.py
python -B check_screen.py --s9 PATH_TO_S9
python -m pip install -r PATH_TO_S9/requirements.txt
python -B replay_screen.py --s9 PATH_TO_S9 --workers 4
```

Use `--seeds 1` with the last command for a quick check on the first seed of every setting. The full run uses all 240 seeds per setting. The default worker count is one. The command `python -B check_screen.py --write recovered.csv` writes the summary to a new file.

## How the two settings were chosen

Each network has 80 nodes and 240 arrows. Eight nodes are reporters. The eight largest positive knockout effects among the other nodes define hits, restricted to nodes at or below the median total degree on the generating graph. Six places are reserved for hubs and two for low-degree nominees. The supplied graph uses the generating arrows for eligibility and scoring. The inferred graph uses iDOP edges estimated from 120 specimens for both steps. In each setting, iDOP-Rank, personalized PageRank (PPR) and regularized Laplacian smoothing (RL, stored as `symmetric`) start from the same absolute change relative to the control mean, based on a separate 48-specimen panel.

For each setting and graph source we counted hits in 480 places. We calculated the two differences in hit counts between iDOP-Rank and its comparators and ranked settings by the smaller difference, highest first. Ranking uses integer differences before rescaling to hits per 200 places. Both leaders were unique. The exploratory ranking used seeds 200000–200239. The independent repeat used seeds 210000–211999 for the selected settings.

| Graph source | Selected setting | iDOP-Rank hits | PPR hits | RL hits | Smaller gain per 200 places |
|---|---|---:|---:|---:|---:|
| Inferred | Modular, reporters anywhere | 114 | 106 | 110 | +1.67 |
| Supplied | Tree, reporters in the last layer | 90 | 75 | 84 | +2.50 |

## Settings

The four layered networks use both `any` (reporters sampled across all nodes) and `terminal` (reporters sampled from the last layer). All other networks use `any` only. Each layered network links successive layers, with at least one parent for each node after layer one. Multiple parents are possible. Tree is the figure label for the narrowing layered network. Each unlayered graph starts with a directed spanning cycle. The reciprocal graph uses a bidirectional cycle. In the remaining unlayered settings, arrows are sampled without replacement using the weights below.

| Stream ID | Structure | Sampling rule or successive layer sizes |
|---:|---|---|
| 0 | random | Equal weights |
| 1 | reciprocal | Add 40 pairs of opposing arrows to the bidirectional cycle |
| 2 | modular | Fivefold weight within each of four 20-node groups |
| 3 | fan_out | Tenfold weight for arrows leaving eight designated nodes |
| 4 | fan_in | Tenfold weight for arrows entering eight designated nodes |
| 5 | layers | 20, 20, 20, 20 |
| 6 | widen | 12, 16, 22, 30 |
| 7 | narrow | 30, 22, 16, 12 |
| 8 | neck | 24, 12, 20, 24 |

The seed sequence is `[114143, seed, stream ID]`. Both reporter placements share the same underlying graph at each seed. The two graph sources also share one set of knockout targets. The number of records includes these paired evaluations.

## Reading the tables

The trial key is `structure, reporters, regime, seed`. The `targets` field lists qualifying knockout hits, with an empty field for a network with none. The three `*_ids` fields contain the ordered nominee pairs. Numeric node IDs start at zero and a vertical bar separates values. In the trial file, each method column counts the hits among its two nominees.

In the summary, `*_hits` gives the raw count. The columns `idop_rank`, `ppr` and `symmetric` give hits per 200 places. The columns `vs_ppr` and `vs_symmetric` give the corresponding differences. Their smaller value is `minimum`, with `min_gain_count` the same quantity in raw counts. Equal counts share a rank. The flags `displayed` and `selected_for_repeat` mark the Figure 6a cells and the two selected combinations, respectively.
