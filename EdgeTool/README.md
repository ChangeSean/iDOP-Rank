# iDOP-Rank edge attribution

This standalone command traces the score exchanged on every directed edge and measures the change in a target's rank when an incoming edge is deleted. The inputs are a directed graph, initial scores, eligibility flags and a quota. The tool uses no phenotype labels. The solver in `ranking.py` is the same as the one in the released S2–S6 analysis.

## Try the five-node example

Run these commands from the EdgeTool directory with Python 3.10 or later. The analysis is offline once the dependencies are installed.

```sh
python -m pip install -r requirements.txt
python -B edge_tool.py --nodes example/nodes.csv --edges example/edges.csv --quota 2 --out example-results
python -B smoke_test.py
```

The example uses arbitrary scores and identifiers. A and B participate in the graph but lie outside the candidate pool. C, D and E compete for two places. C and D lead before transfer. E receives 0.627972 from A and 0.264336 from B, moving from 4.2 to 5.092308 and from third to second place. Either single deletion moves E back to third.

D → E has zero flow at baseline. After the two initially active incoming edges are removed, D → E becomes active and E scores 4.266667. Removing all three incoming edges leaves E at 4.2. This example shows why the amount transferred at baseline and the effect of deleting an edge are different quantities.

## Input and selection

Both files are UTF-8 CSVs with headers. Supply every graph node, including isolated nodes.

| File | Columns | Meaning |
| --- | --- | --- |
| `nodes.csv` | `gene,p,eligible` | Unique case-sensitive ID, finite nonnegative initial score, and 1/0 or true/false for membership in the fixed candidate pool |
| `edges.csv` | `source,target` | One unit-weight arrow per ordered pair. Both endpoints must be present in the node table. Self-loops and duplicate arrows are rejected. |

Set `eligible` before scoring. For the manuscript examples the pool consists of evaluable nodes whose total degree is at or below the full graph median. All graph nodes exchange scores. Only eligible nodes can take one of the `--quota` places. The pool, quota and initial scores stay fixed during deletion tests. Ranks start at one and follow descending score, with exact ties resolved by gene ID in Unicode order.

By default the tool tests nodes that enter the top *k* after transfer. Repeat `--target` to replace this default with an explicit list of eligible nodes. For example, to examine both E and D, use a fresh or empty output directory.

```sh
python -B edge_tool.py --nodes example/nodes.csv --edges example/edges.csv --quota 2 --target E --target D --out selected-results
```

The common coefficient `--strength` defaults to 0.1. For an arrow from *j* to *i*, the flow is `strength × max(score[j] − score[i], 0)`. Each node's score equals its initial score plus all incoming flows minus all outgoing flows. Flows use the final equilibrium scores. An active edge has strictly positive flow in the numerical solution.

## Reading the output

* **nodes.csv** gives every node's input, raw and active in- and out-degree, incoming and outgoing amounts, net transfer, final score and balance residual. Ranks and cutoff gaps are blank outside the pool. Each cutoff gap subtracts the score at rank *k* at the corresponding stage. The statuses are `entered`, `retained`, `exited`, `outside` and `ineligible`. A positive rank gain equals the number passed minus the number that passed the node. A node can gain rank while losing score.
* **edges.csv** includes each arrow once, including inactive arrows. The initial and final gaps are source minus target. Shares divide baseline flow by total target inflow or total source outflow. A zero denominator leaves the share blank.
* **deletions.csv** records each new equilibrium and the target's rank, score and membership before and after deletion. `single_active` removes one initially positive incoming edge. `joint_active` removes all such edges together. `all_incoming` removes every structural incoming edge, including initially inactive ones. Both joint labels are retained when the sets coincide. Empty deletion sets produce no rows. `removed_sources` is a JSON list. A positive `rank_loss` means the target moved down the list. `removed_flow` is measured before deletion. `score_change` is the recomputed score minus the baseline score. `newly_active_edges` counts previously inactive arrows across the graph that carry positive flow after deletion.
* **summary.json** lists entrants and tested targets, counts the recalculations, and reports the total score residual (final minus initial sum), the largest absolute node balance residual and the difference between total incoming and outgoing flows. Each deletion row also reports its own total score residual.

For a selected target *i* and a pool larger than *k*, `baseline_margin` equals the target's equilibrium score minus the score at rank *k* + 1 before deleting edges. For a single active incoming edge of flow *f*, `certified_retained` is true when the margin exceeds `2 × f + 1e−8 × max(1, max(p))`. This is a sufficient condition for remaining selected. A false flag leaves membership undecided. Blank flags denote cases outside the criterion. The tool recomputes every listed scenario, including certified cases, and raises an error if a certified target loses its place.

## Test retention without every refit

The default run above reports scores and ranks for every deletion. Add `--retention-only` to test shortlist membership after deleting each active input individually. This mode omits joint deletions.

```sh
python -B edge_tool.py --nodes example/nodes.csv --edges example/edges.csv --quota 2 --retention-only --out retention-results
```

For each selected target, `retention.py` bounds the target's loss using its positive inputs and outgoing flows. The bound also accounts for the possible gain of an excluded competitor using the sender's positive outputs. A score margin above this combined limit, including numerical allowances, guarantees retention. Every undecided case gets a full refit. This includes both single deletions in the example, explicit targets outside the shortlist and cases where the quota fills the pool.

In this mode, `deletions.csv` adds four fields. `local_drop_bound` bounds the score loss and `local_limit` includes the competitor gain. Both are blank where the test is inapplicable. A true `local_certified_retained` records a skipped refit. Such rows have `selected_after=true`, `lost_nomination=false` and `refit_performed=false`. Their post-deletion scores, ranks, changes and solver diagnostics are blank. The original `certified_retained` field always denotes the twice-flow rule.

In `summary.json`, `single_active_tests` counts all rows. `skipped_refits` and `local_certified_retained` count the rows settled by the local bound. `deletion_solves` and `single_active_solves` count only actual refits.

## Verify against the supplementary tables

The synthetic tests are self-contained. The following optional check also reads the released S2 and S5 tables. Pass either the folder containing `S2-S6` or the `S2-S6` folder itself.

```sh
python -B smoke_test.py --tables ../Tables
```

For the skin and head and neck contexts, the test uses `S2_edges_human.csv` and takes `p_relative` and `low AND evaluable` from `S2_nodes.csv`. It checks all 1,822 scores, incoming and outgoing amounts, both sets of 927 ranks and the shortlist crossings. It also checks the single-edge deletions ANXA5 → TSG101 and MAPK1 → TSG101 against `S5_edge_removal.csv`. The 93-place quota stays fixed. Model deletions measure the dependence of a nomination on the graph. Experimental phenotypes are evaluated separately.
