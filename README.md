# iDOP-Rank

**Which edges contribute to a candidate’s score, and which affect its selection?** iDOP-Rank traces directed score transfers and tests how removing an edge changes the recipient’s score and rank.

This repository accompanies *iDOP-Rank: tracing score changes to individual edges in directed biological networks* by Zishan Qian and Rongling Wu.

## Software and tests for version 1.1.2

This release simplifies [Figure 1](figures/current/Figure_1/caption.txt) and [Figure 4](figures/current/Figure_4/caption.txt). The yeast example shows signed changes beside the corresponding proteins. The cancer panels share one set of method labels and mark medians and interquartile ranges directly. The solver, study inputs and numerical results are unchanged.

[GitHub release v1.1.2](https://github.com/ChangeSean/iDOP-Rank/releases/tag/v1.1.2) · [Zenodo version history](https://doi.org/10.5281/zenodo.25759955)

The [MIT licence](LICENSE) covers the original implementation. [Data sources and terms](THIRD_PARTY_NOTICES.md) describe the study inputs. The synthetic examples and the [complete simulation screen](architecture/README.md) run without access to the empirical proteomes.

~~~sh
python -B architecture/check_screen.py
~~~

This check reconstructs the two settings chosen from 13 tested combinations in Figure 6. For the empirical analyses, see the [source manifest](sources/Source_manifest.csv) and the [reproduction guide](REPRODUCIBILITY.md). See [Figures 1 and 4](REPRODUCIBILITY.md#figures-1-and-4) for instructions on using the accompanying figure data.

## Trace a nomination

[EdgeTool](EdgeTool/README.md) accepts a directed graph and initial scores. Run the synthetic example from the repository root with the project dependencies installed.

~~~sh
python -m pip install -r requirements.txt
python -B EdgeTool/smoke_test.py
python -B EdgeTool/edge_tool.py --nodes EdgeTool/example/nodes.csv --edges EdgeTool/example/edges.csv --quota 2 --out recomputed/edges
~~~

For each entrant, compare the original transfer with the recipient’s score loss after solving again. The two quantities differ because the remaining edges adjust. [The largest-transfer check](checks/S11/certify_top.py) tests a sufficient condition, bounds the drops and verifies an exact counterexample.

If the only question is whether the recipient keeps its place, append `--retention-only` and choose a fresh output folder. The [local bound](EdgeTool/retention.py) tests each active input separately. EdgeTool refits only unresolved cases and omits joint deletions. Scores and ranks after deletion stay blank for skipped refits. In the yeast and ProCan analyses, this test certified 979 of 994 retained nominations across 1,167 single-edge deletions.

## Rebuild the edge analysis

Use the separate manuscript data ZIP. This command rebuilds all nine Table S11 analysis tables from the original graph and node records, without reading the archived S11 results.

~~~sh
python -B replay_attribution.py --supplement ../iDOP-Rank_Supplementary_Data.zip --out recomputed/attribution --smoke-test
~~~

The replay also writes `switch_audit.csv`. The [switch audit](checks/S11/check_switches.py) compares a fixed-active-set Sherman–Morrison update with a full nonlinear refit for each deletion. [Results to check](VALIDATION.md) include agreement on shortlist membership, the ordering of score losses and the two cutoff cases. See [S11](checks/S11/README.md) for the fields and [S10](checks/S10/README.md) for the ranking comparisons. The [current plotting scripts](figures/current/) follow Figures 1–6 and S1. [Figure 2](figures/current/Figure_2/plot.py) compares edge choices and shows how the retention bounds perform against full refits.

## Run a small example

From the repository root, use a clean Python 3.13 environment. After installation, the tests and synthetic example run offline.

~~~sh
python -m pip install -r requirements.txt
python workflow.py verify
python workflow.py demo
~~~

Open [the synthetic inputs](example/README.md) to see the data format. The demonstration infers a graph from 160 simulated samples and 24 nodes, then selects three hubs and two low-degree nodes. The worked example uses no knockout labels.

| Output under `recomputed/demo/` | Contents |
| --- | --- |
| `graph/edges.csv` | Directed source and target pairs |
| `graph/power_fits.csv` | Descriptive power-law diagnostics |
| `list/nominations.csv` | Selected hubs and low-degree candidates |
| `list/scores.csv` | Initial and final scores, total degree, incoming and outgoing transfers and within-pool rank |
| `list/transfers.csv.gz` | Individual directed transfers, including zeros |

## Rank your own nodes

For a measured panel, start with a CSV of independent samples in rows and nodes in columns. The first column holds unique sample IDs. Use positive finite measurements on a linear scale, unique node IDs and nonconstant profiles. Handle missing values before inference.

~~~sh
python infer.py --matrix example/matrix.csv --out recomputed/graph --power
python nominate.py --edges recomputed/graph/edges.csv --prior example/prior.csv --hubs 3 --low 2 --out recomputed/list
~~~

For an existing directed graph, run the second command with your edge list. Use one row per directed pair in `source,target`, with no duplicates or self-loops. The score table has columns `gene,abundance` for a unique identifier and a finite nonnegative starting score on a common scale. Include every node, including isolates, and at least one positive score. Optional columns are `symbol` and `eligible`. A zero in `eligible` excludes a node from selection while keeping it in the graph.

Total degree is in-degree plus out-degree. Nodes at or below the graph-wide median form the low-degree pool. Within that pool, eligible nodes are ranked by final score. Eligible nodes above the median are ranked by degree for the hub places. The input identifiers break exact ties in the nomination command.

## Inspect a transfer

For a source `j` and target `i`, the unit-weight rule is `f(j → i) = 0.1 × max(r[j] − r[i], 0)`, where `r` is the final score vector. Each node's final score equals its initial score plus incoming transfers minus outgoing transfers. The sum is conserved. Rank depends on other nodes in the pool, so a node can improve its position while losing score.

~~~python
import numpy as np
import pandas as pd
from ranking import graph, idop_rank

edges = pd.DataFrame({"source": ["A"], "target": ["B"]})
g = graph(["A", "B"], edges)
r, received, sent = idop_rank(g, np.array([11.0, 1.0]), strength=0.1)
print(r, received, sent)
~~~

## Reproduce the paper

The current analysis uses a relative difference in means on the linear abundance scale. The default is `abs(mean_focal - mean_reference) / mean_reference`. The reference mean must be positive. The function `initial_score.py` also offers absolute log contrasts and standardized effects. For yeast, the analysis combines stratum-specific means with the weights in the supplement. The `abundance` field in the command-line input holds a starting score that the user supplies.

Use the [reproduction guide](REPRODUCIBILITY.md) to match the current figures to the numerical inputs. The standalone simulation under `figures/Figure_2/` reproduces the earlier v1.0.0 layout. The modular benchmark is Figure 5 in the current paper.

**Verify Tables S1–S9** with the separate supplementary data archive supplied with the manuscript.

~~~sh
python -B workflow.py reproduce --supplement ../iDOP-Rank_Supplementary_Data.zip --out recomputed/paper
~~~

See the [reproduction guide](REPRODUCIBILITY.md) for analysis boundaries, dependencies and optional settings. The [expected results](VALIDATION.md), [data sources](THIRD_PARTY_NOTICES.md), [source provenance](SOURCE_PROVENANCE.json), [AI disclosure](AI_USE.md) and [software citation](CITATION.cff) accompany the analysis code.
