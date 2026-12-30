# Figure 2. Edge attribution and shortlist retention

Use the five Table S11 files from the [attribution replay](../../../REPRODUCIBILITY.md#current-figure-2-and-membership-checks) or the manuscript supplement. Copy [plot.py](plot.py) next to the five files and run `python -B plot.py`. The [caption](caption.txt) includes alt text. We held the inputs, eligible pool, quota and tie rule fixed throughout. Scores and rank changes after deletion come from refitting the equilibrium. All screening rules use the original equilibrium.

- **a**. Each row of `S11_entrants.csv` is a yeast protein or a protein–lineage pair that crossed the shortlist cutoff. Net change is inflow minus outflow. Places gained equal the initial rank minus the final rank.
- **b**. Each positive incoming edge in `S11_edges.csv` contributes one point. The x coordinate is the base-10 logarithm of the original transfer and the y coordinate is the base-10 logarithm of the recipient’s loss after deletion. The dashed line marks equal values.
- **c**. For each entrant with at least two active inputs, the first successful test identifies the edge whose removal causes the greatest loss. Write f1 and f2 for the two largest inflows and m for the number of positive inflows. The flow-ratio test uses f1/f2 > 1 + λ + λ²(2 + λ)/(1 + mλ). The residual test uses the gradient after a fixed-activity update to bound each score loss. It succeeds when the lower bound for the leading transfer exceeds all competing upper bounds. Full refits resolve any remaining cases. The dot colours show 182, 23 and 8 cases respectively, giving cumulative totals of 182, 205 and 213. See `S11_top_candidates.csv` and Supplementary Notes 2–3.
- **d**. For each of the same 213 entrants, choose one positive incoming edge by maximizing either the initial score of the source (`source_input`) or the original equilibrium transfer (`flow0`). Blue counts choices yielding the largest loss. Orange counts exits. Under uniform random choice, the expected number of exits is the sum over entrants of the fraction of active inputs whose deletion causes exit (32.15).
- **e**. For an original transfer f > 0 from j to i, M is the score of i minus the original score at rank k + 1. Let m count positive inflows to i and n count positive outflows from j, including the tested arrow in each count. Put ν = λ/(1 + λ), a = 1 + (m − 1)ν and b = 1 + (n − 1)ν. For each positive outflow g from i, add min(ag/f, ν) to the denominator in U = f/[a + Σ min(ag/f, ν)]. Apply the three tests separately to all 1,167 deletions.

| Figure label | Decision rule | Source in S11 |
| --- | --- | --- |
| Basic | Certify retention if M > 2f | `S11_margins.csv` → `certified_retained` |
| Input count | Certify retention if M > f/a + νf | `S11_local.csv` → `count_only` |
| Local | Certify retention if M > U + νf/b | `S11_local.csv` → `local` |
| Full refit | Recompute the equilibrium without the edge. Retain i if its new rank is at most k. | `S11_edges.csv` → `deleted_rank`, `out` |

Grey denotes an unresolved case. The local rule certified 979 retentions and left 188 cases to refit, of which 15 retained their place and 173 exited. The full-refit row reports the outcomes of all 1,167 deletions. For numerical tolerances see Supplementary Notes 1 and 4 and the [retention code](../../../checks/S11/retention.py).

- **f**. Single means at least one individual deletion caused exit. Joint only means the entrant exited only when all incoming edges were removed together. Retained means it stayed on the shortlist after both individual and joint deletions. Band widths count entrants.
