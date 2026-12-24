# Reproducing iDOP-Rank

Run commands from the repository root in a fresh Python environment. The reference environment used Python 3.13.1. The `requirements.txt` file covers ranking and table checks. The optional `requirements-figures.txt` adds plotting packages. Simulation dependencies are pinned in `checks/S8/requirements.txt` and `checks/S9/requirements.txt`. Enable Python assertions when running the checks.

~~~sh
python -m pip install -r requirements-figures.txt
python -B workflow.py verify
python -B workflow.py demo --out recomputed/demo
python -B figures/Figure_2/replay.py --out recomputed/figure2
~~~

Choose a new output directory on each run. Verification checks the tracked code and input hashes and runs offline tests. The demo uses synthetic protein measurements and a synthetic prior. The figure replay uses the saved simulations for the article. It rebuilds generating degrees from the original seeds for the complementary endpoint, reads the simulated knockout identities and nomination lists, checks all three paired intervals, and produces Figure_2.pdf, Figure_2.png and preview.png. The example network and plotted matrices are synthetic. The [endpoint guide](figures/Figure_2/endpoint.md) describes the statistics. The individual check commands in that guide can also run in the replay output directory.

## Table checks using the manuscript data

~~~sh
python -B workflow.py reproduce --supplement ../iDOP-Rank_Supplementary_Data.zip --out recomputed/paper
~~~

Use the supplied archive containing `Tables/SHA256SUMS.txt`. The program checks the recorded digest of the manifest and every listed file, then copies the data into a temporary directory. The executable files come from this checkout. The output directory receives a log for each of 13 checks and a verification.json report. The default checks the observed ranks and two rewires per study plus the saved probability calculations. Add `--full-rewires` to recompute all 250 rewired graphs per study. `--supplement` specifies the input ZIP and `--out` defaults to recomputed/paper.

| Table | What is checked |
| --- | --- |
| S1 | Knockout hits, overlaps, Table 1, turnover of nominations and the paired comparison in Figure 2e |
| S2–S6 | Input scores, equilibrium transfers, low-degree lists, screen summaries, matched comparisons, examples and graph controls |
| S7 | Sample size, density and noise across 27 conditions |
| S8 | Selection among 30 inputs, observed counts and resampling |
| S9 | Four displayed network settings, independent repeat, Tree confirmation and the reverse-arrow series |

The empirical checks start at the archived graphs and summary measurements. Patient-level examples have separate checks. The full provider data remain at the original sources. See the documentation in the corresponding table folders for phenotype definitions, graph construction and resampling.

## Simulation generation and figures

The longer simulation runs are optional. For S8, use the commands in Tables/S8/S8_guide.md in a working copy of the extracted directory. For S9, a standalone replay uses the files in `checks/S9` copied to a fresh directory. Run `python -B structures.py`, then `python -B confirm.py` and `python -B check_S9.py` there. The original exploratory search considered 13 settings. The replay uses the four displayed settings and the two original repeat choices. The scripts preserve the seed identifiers.

Plotting scripts for the main figures and Figure S1 are under `figures/`. For each panel set other than Figure 2, extract the corresponding inputs from iDOP-Rank_Figure_Source.zip and run `python -B plot.py` in the matching Plotting/Figure_* directory. The repository contains the same plotting code. The reference figures use Arial. The example graph in Figure 3b can also be rebuilt with `python -B rebuild_examples.py PATH_TO_S9` using the corresponding supplementary folder.
