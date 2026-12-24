# iDOP-Rank

**Which low-degree nodes should join a fixed set of hubs in a perturbation screen?** iDOP-Rank allocates the two groups separate places and reports the score transferred on each directed edge.

This repository accompanies *iDOP-Rank: prioritizing low-degree nodes through directed score transfer in biological networks* by Zishan Qian and Rongling Wu.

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

**Reproduce Figure 2 from the bundled simulations** with two low-degree nominations per network. These commands recompute the paired intervals, check the recorded counts and draw the figure without downloading a study dataset.

~~~sh
python -m pip install -r requirements-figures.txt
python -B figures/Figure_2/replay.py
~~~

**Verify Tables S1–S9** with the separate supplementary data archive supplied with the manuscript.

~~~sh
python -B workflow.py reproduce --supplement ../iDOP-Rank_Supplementary_Data.zip --out recomputed/paper
~~~

See the [reproduction guide](REPRODUCIBILITY.md) for analysis boundaries, dependencies and optional settings. The [expected results](VALIDATION.md), [data sources](THIRD_PARTY_NOTICES.md), [source provenance](SOURCE_PROVENANCE.json), [AI disclosure](AI_USE.md) and [software citation](CITATION.cff) accompany the analysis code.
