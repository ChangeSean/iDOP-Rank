# Validation record

The analysis was checked on Windows using Python 3.13.1, NumPy 2.5.0, pandas 3.0.3, SciPy 1.18.0, scikit-learn 1.9.0 and threadpoolctl 3.6.0. Commands are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Standalone checks

Four tests check score conservation and isolated nodes, one-way transfer on a single edge, quota and eligibility handling, and the full synthetic example. All four passed. The demonstration returned 116 directed edges, three hubs (P09, P11 and P20) and two low-degree candidates (P08 and P05). These are artificial identifiers.

## Checks with the manuscript supplement

All 64 archive checksums passed. The 32-protein demonstration produced 305 directed edges and nominated YBL017C and YBL015W in the two low-degree places. On the archived yeast graph, 1,576 nodes and 46,316 directed edges yielded 141 hubs and 47 low-degree nominations. PSP1 ranked 30th among 461 eligible low-degree proteins.

The three yeast output files and all 12 files for Tables S1–S7 matched the distributed reference data. The workflow compares parsed values and table structure. For floating-point values, it uses relative tolerance 1e−10 and absolute tolerance 1e−12. Compressed file headers can vary.

| Benchmark | Result |
| --- | --- |
| Table S1, 200 low-degree places on inferred networks | 53 hits for iDOP-Rank, 8 for degree within the pool, 7 for ordinary PageRank, 52 for personalized PageRank and 52 for undirected scoring |
| Table S5, 10% cutoff in yeast | PSP1 and TSA2 fell outside both the degree and ordinary PageRank lists |
| Table S5, 10% cutoff in human cells | CCT4, CRKL and ENO1 in head and neck models and CYC1, UQCRC1 and UQCRC2 in lymphoid models fell outside both lists |
| Table S7 | All 27 settings matched the stored robustness summary |

These checks assess computational reproducibility from the inputs specified in the guide.
