# Reproducing iDOP-Rank

Run commands from the repository root in a fresh Python environment. The reference environment used Python 3.13.1. The `requirements.txt` file covers ranking and table checks. The optional `requirements-figures.txt` adds plotting packages. Simulation dependencies are pinned in `checks/S8/requirements.txt` and `checks/S9/requirements.txt`. Enable Python assertions when running the checks.

~~~sh
python -m pip install -r requirements-figures.txt
python -B workflow.py verify
python -B workflow.py demo --out recomputed/demo
python -B figures/Figure_2/replay.py --out recomputed/figure2
~~~

Choose a new output directory on each run. Verification checks the tracked code and input hashes and runs offline tests. The demo uses synthetic protein measurements and a synthetic prior. This standalone figure replay uses the v1.0.0 layout of the modular simulations. It rebuilds generating degrees from the original seeds for the complementary endpoint, reads the simulated knockout identities and nomination lists, checks all three paired intervals, and produces Figure_2.pdf, Figure_2.png and preview.png. The example network and plotted matrices are synthetic. The [endpoint guide](figures/Figure_2/endpoint.md) describes the statistics. The individual check commands in that guide can also run in the replay output directory.

## Edge analysis and ranking comparisons

~~~sh
python -B replay_attribution.py --supplement ../iDOP-Rank_Supplementary_Data.zip --out recomputed/attribution --smoke-test
~~~

The [S11 replay](checks/S11/README.md) stages verified data and repository code in a temporary folder. It writes nine tables, logs and a verification report in the chosen output folder. The full replay recomputes all deletions to validate the certificates. The optional smoke test checks EdgeTool’s `--retention-only` mode against exhaustive refits. The synthetic [EdgeTool example](EdgeTool/README.md) also runs without manuscript data.

### One-way switches

The same replay runs [check_switches.py](checks/S11/check_switches.py) by default. It reads the newly rebuilt `S11_edges.csv` and `S11_local.csv` and the original S2 inputs. For each single-edge deletion it solves the one-sided model again and compares the recipient's rank and selection with a Sherman–Morrison update that holds the original active set fixed. This extra verification pass is outside the membership timing experiment.

Inspect `switch_audit.csv` for all queries. The `counts` and `membership_differences` entries in `verification.json` report the totals and the two cases at rank 93. The [field guide](checks/S11/README.md#one-way-edge-switches-and-the-shortlist-cutoff) explains the gap tolerance and how to rerun this check alone from an extracted supplement.

### Current Figure 2 and membership checks

See the [panel guide](figures/current/Figure_2/README.md) for the formulas, the input columns and the distinction between unresolved and excluded cases. The [caption](figures/current/Figure_2/caption.txt) accompanies the 178 × 90 mm figure. The six panels use the S11 results from the preceding command.

To draw the six attribution panels from the new results, copy the current plotting script into the replay output. It reads `S11_entrants.csv`, `S11_edges.csv`, `S11_margins.csv`, `S11_local.csv` and `S11_top_candidates.csv` there.

~~~sh
python -B -c "import shutil; shutil.copyfile('figures/current/Figure_2/plot.py', 'recomputed/attribution/plot.py')"
python -B recomputed/attribution/plot.py
~~~

The optional timing experiment uses the extracted S2–S6 folder. Replace the path below with the folder containing the original S2 data. Use a fresh output file. The comparison runs four paired trials in one process. See [timing details](checks/S11/S11_timing.md) and [expected counts](VALIDATION.md).

~~~sh
python -B -E -X utf8 checks/S11/benchmark_retention.py --source ../Tables/S2-S6 --out recomputed/attribution/timing.csv
~~~

For Table S10, extract the data archive and use the scripts in `checks/S10/` in the extracted `S10/` folder, alongside the numeric records. Follow the [Table S10 instructions](checks/S10/README.md). The original S1–S9 manifest and checks remain fixed.

## Table checks using the manuscript data

~~~sh
python -B workflow.py reproduce --supplement ../iDOP-Rank_Supplementary_Data.zip --out recomputed/paper
~~~

Use the supplied archive containing `Tables/SHA256SUMS.txt`. The program checks the recorded digest of the manifest and every listed file, then copies the data into a temporary directory. The executable files come from this checkout. The output directory receives a log for each of 13 checks and a verification.json report. The default checks the observed ranks and two rewires per study plus the saved probability calculations. Add `--full-rewires` to recompute all 250 rewired graphs per study. `--supplement` specifies the input ZIP and `--out` defaults to recomputed/paper.

| Table | What is checked |
| --- | --- |
| S1 | Knockout hits, overlaps, sensitivity to input, turnover and paired comparisons |
| S2–S6 | Input scores, equilibrium transfers, low-degree lists, screen summaries, matched comparisons, examples and graph controls |
| S7 | Sample size, density and noise across 27 conditions |
| S8 | Selection among 30 inputs, observed counts and resampling |
| S9 | Four displayed network settings, independent repeat, Tree confirmation and the reverse-arrow series |

The empirical checks start at the archived graphs and summary measurements. Patient-level examples have separate checks. The full provider data remain at the original sources. See the documentation in the corresponding table folders for phenotype definitions, graph construction and resampling.

## Simulation generation and figures

The longer simulation runs are optional. For S8, use the commands in Tables/S8/S8_guide.md in a working copy of the extracted directory. For S9, a standalone replay uses the files in `checks/S9` copied to a fresh directory. Run `python -B structures.py`, then `python -B confirm.py` and `python -B check_S9.py` there. The original exploratory search considered 13 settings. The replay uses the four displayed settings and the two original repeat choices. The scripts preserve the seed identifiers.

The scripts under `figures/current/` follow the current manuscript. Extract `iDOP-Rank_Figure_Source.zip`, place the corresponding scripts in each `Plotting/Figure_*` directory beside its data and run `python -B plot.py` there. The reference figures use Arial. To rebuild the networks for Figure 6b, run `python -B rebuild_examples.py PATH_TO_S9` in the Figure 6 directory. The folders directly under `figures/Figure_*` retain the v1.0.0 layout.

### Figures 1 and 4

Extract the accompanying `iDOP-Rank_Figure_Source.zip`. In each folder below, use the included script or copy the matching `plot.py` from this release. Run `python -B plot.py` in that folder. Each script reads the CSV files next to it and writes a vector PDF, a 600 dpi PNG and a preview. The empirical input files are distributed with the article.

- [Figure 1](figures/current/Figure_1/caption.txt) uses `S0_abundance.csv`, `S0_edges.csv`, `S0_nodes.csv` and `S0_totals.csv` in `Plotting/Figure_1`. Panels a and b share protein names. Panel b shows 100 × (adjusted aneuploid mean / adjusted euploid mean − 1). Divide the absolute percentage change by 100 for the input. Panel d shows transfers within the displayed set. Panel e ranks the seven proteins using scores computed on the full network.
- [Figure 4](figures/current/Figure_4/caption.txt) uses `comparison.csv`, `crkl_transfers.csv`, `effects.csv`, `examples.csv`, `removed.csv` and `resampling.csv` in `Plotting/Figure_4`. Panels a–c share the eight method labels at left. In d–f the open circles and thick bars show the medians and interquartile ranges. In i each dot stands for a paired bootstrap sample. The relative input selected CAD in 451 + 46 = 497 samples and the log₂ input in 46 + 0 = 46.

## Full Figure 6 screen and empirical sources

Run the first command in this repository. The second recreates 6,240 screening records from seeds using the original S9 generator. Four settings are shown in Figure 6a. The archive contains the entire selection among 13 combinations of network structure and reporter placement.

~~~sh
python -B architecture/check_screen.py
python -B architecture/replay_screen.py --s9 checks/S9 --workers 4
~~~

After extracting the supplementary data ZIP, run the following from the extraction root. The first command also checks the displayed rows and the settings chosen for the independent repeat. The second checks all 32,022 CRISPR tests against the S2 labels, with a separate Benjamini–Hochberg adjustment for each lineage.

~~~sh
python -B architecture/check_screen.py --s9 Tables/S9
python -B inputs/check_inputs.py --s2 Tables/S2-S6
~~~

The empirical analyses use ten percent of the eligible pool, rounded up. The simulation selection reserves two places alongside six hubs. EdgeTool uses the gradient tolerance in the article. The S8 batch solver scales each input vector to sum to one and uses a tolerance of 2e-13.
