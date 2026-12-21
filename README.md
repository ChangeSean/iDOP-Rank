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

The [reproduction guide](REPRODUCIBILITY.md) explains how to use the separate `iDOP_supplement.zip` to regenerate the yeast nominations and Tables S1–S7. The [validation record](VALIDATION.md) lists the checks and expected results. The [data sources](THIRD_PARTY_NOTICES.md), [file provenance](SOURCE_PROVENANCE.json) and [AI disclosure](AI_USE.md) accompany the analysis code.

The manuscript uses **iDOP-Rank**. Python and table files use `idop_rank`. A machine-readable software citation is available in [CITATION.cff](CITATION.cff).
