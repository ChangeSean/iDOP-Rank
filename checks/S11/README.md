# Table S11. Edge contributions and deletion sensitivity of new nominees

## From this checkout

Use the [repository replay](../../replay_attribution.py) from the project root. It stages data from the supplementary ZIP, runs the scripts from this checkout and creates a new output directory. Pass a fresh path on each run.

~~~sh
python -B replay_attribution.py --supplement ../iDOP-Rank_Supplementary_Data.zip --out recomputed/attribution --smoke-test
~~~

The replay creates nine data tables, logs and `verification.json`. It uses the original S2 inputs and repository scripts. The optional smoke test compares [EdgeTool](../../EdgeTool/README.md) in full and `--retention-only` modes. The timing experiment runs separately. Its recorded measurements are in the supplementary archive.

## From the extracted supplementary archive

Run these commands from the directory containing S11. The script detects
either `S2-S6/` or `Tables/S2-S6/` alongside `S11/`. It uses Python,
NumPy, pandas, SciPy and threadpoolctl with the original `ranking.py` from S2-S6.
The first command checks the published tables without writing files.
The second regenerates the four full-refit tables and verifies them.
The remaining commands verify the five derived tables. Add `--write`
to each of these commands to regenerate the corresponding tables.

~~~sh
python -B S11/check_S11.py
python -B S11/check_S11.py --write
python -B S11/margins.py
python -B S11/certify_top.py
python -B S11/check_attribution.py
python -B S11/check_switches.py
~~~

For `check_S11.py`, use `--source path/to/S2-S6` for another location or
`--workers 1` for serial execution. This step defaults to four workers.
The program runs offline.
It reads S2_nodes, S2_edges_yeast, S2_edges_human, S5_fixed_input,
S5_transfers, S5_edge_removal and S6_rewires from the same source folder.

## Selection and scoring

An entrant is a protein outside the input shortlist that enters the
iDOP-Rank shortlist in the same context. The unit is a yeast protein
or a ProCan protein–lineage pair. The original pool contains evaluable
proteins with total in-degree plus out-degree at or below the full-graph
median. The quota is 10% rounded up, giving 47 of 461 proteins in yeast
and 93 of 927 proteins in each of 18 ProCan lineages. Rank 1 is highest.
Exact score ties are ordered by ascending gene identifier.

For every context, the script reconstructs the original directed graph and
checks the absolute change relative to the reference mean, `p`, against
the S2 group means. The solver uses unit arrow weights and a penalty of
0.1. At equilibrium the direct contribution from source j to target i is
`flow = 0.1 max(score_j − score_i, 0)`. Each node satisfies
`score = input + received − sent`. Total input equals total score and
total received equals total sent. These checks cover all nodes in every
solve. For the original graph the script also checks S2 scores, transfers,
degrees and both pool rankings, entrant identities and incoming transfers
in S5, and the observed ranks in S6.

## Edge deletion

Each refit starts from the original graph, uses the same input on every
node, and preserves the original candidate pool and quota. The script
removes one incoming arrow carrying positive flow and solves the entire
graph again. It repeats this process separately for every positive
incoming arrow. The first such refit uses the largest flow, with exact
ties broken by ascending source identifier. A further refit removes
**all** arrows directed into the entrant together, including those with
zero original flow. Outgoing arrows remain present. Previously inactive
arrows can carry flow after an individual deletion.

The target's direct flow is measured on the original graph. Its score drop
is the original score minus the new equilibrium score. The drop includes
adjustments to other incoming and outgoing transfers. A positive rank loss
means that the entrant moved down the list. An exit occurs when the new
rank exceeds the quota. These graph edits measure sensitivity of a
nomination. The screen label is carried forward from S2 and does not enter
any fit.

For entrants without positive inflow, the script checks that removing
all incoming arrows leaves the score unchanged within solver tolerance
and preserves the rank. It records the original score and rank for both
deletion summaries, zero drops and no exit. Source, share and maximum
agreement fields are blank when no source qualifies.

## Data dictionary

**S11_entrants.csv** has one row per entrant. Join by `study`, `context`
and `gene`. The corresponding display label is `symbol`.

| Fields | Meaning |
|---|---|
| `quota`, `hit`, `degree` | Original shortlist length, S2 screen label and total degree. |
| `degree_best`, `pagerank_best`, `outside_both` | Best tied topology ranks and whether both exceed the quota. |
| `input_rank`, `rank`, `gain` | Ranks before and after transfer and their difference, input rank minus final rank. |
| `passed`, `passed_by` | Numbers of candidates overtaken by the entrant and overtaking it. Their difference equals gain. |
| `input`, `score`, `received`, `sent`, `net` | Original input and equilibrium score, incoming and outgoing totals, and received minus sent. |
| `n_incoming`, `n_positive` | All arrows into the entrant and those carrying strictly positive flow. |
| `top_source`, `top_symbol`, `top_flow`, `top_share` | Largest contributor, its symbol, original flow and fraction of total received. |
| `top_score`, `top_rank`, `top_drop`, `top_out` | Score, rank, drop and exit after deleting the largest contributor's arrow. |
| `all_score`, `all_rank`, `all_drop`, `all_out`, `all_sent` | Corresponding values after deleting all incoming arrows together, plus outgoing flow after this refit. |
| `max_drop`, `max_drop_source`, `max_drop_symbol` | Largest individual score drop and source causing it. Among drops within 1e−10 of the maximum, the earliest in flow order is shown. |
| `top_is_max`, `any_single_out`, `n_single_out` | Whether the highest-flow source attained that maximum within 1e−10, whether any single deletion caused exit and how many did. |
| `rewire_selected`, `rewire_frequency`, `rewire_median_rank` | Selections among the 250 S6 in- and out-degree-preserving rewires, count divided by 250 and median rank. |
| `rewire_p`, `rewire_q` | S6 rank-tail probability (one plus the count ranked at least as high, divided by 251) and its within-study Benjamini–Hochberg adjustment. These refer to rewiring. |

**S11_edges.csv** repeats the entrant fields for each incoming arrow with
positive flow. Use the entrant key plus `source` for an individual row.

| Fields | Meaning |
|---|---|
| `source`, `source_symbol`, `source_score` | Source identifier, label and original equilibrium score. |
| `flow`, `share`, `flow_rank` | Original contribution, fraction of the entrant's inflow and descending position among contributors. |
| `deleted_score`, `deleted_rank`, `deleted_received`, `deleted_sent` | Target score, rank and flow totals after removing this arrow alone. |
| `score_drop`, `rank_loss`, `out` | Original minus refitted score, refitted minus original rank and exit indicator. |
| `drop_minus_flow`, `drop_over_flow`, `is_max_drop` | Difference and ratio of score drop to original flow, and whether the drop attained the maximum for this entrant within 1e−10. |

**S11_summary.csv** contains one row per study and a combined row.
Counts refer to entrants except for `contexts`, `positive_edges`,
`edge_out` and `single_drop_*`. The last three types count arrows or
individual deletion trials. `multi_inflow` and `multi_top_is_max` restrict
the source comparison to entrants with at least two positive incoming
arrows. `all_only_out` counts exits after joint removal when every
single deletion retained the entrant. The top-share and score-drop
medians for entrants use positive-inflow cases. Drop-to-flow statistics
weight each positive edge once. Rewiring frequencies use all entrants.

**S11_checks.csv** records context sizes, quotas, solve counts and original
score and flow sums. The baseline balance error and discrepancy against S2
refer to the original fit. The three final maxima cover every solve in the
context and quantify the node balance residual, total input–score difference
and difference between total received and sent. All errors are absolute.

## Audit totals

The 19 contexts yield 248 entrants, including 238 with positive inflow
and 213 with multiple contributors. The 1,434 full solves comprise
19 original fits, 1,167 single deletions and 248 joint deletions.
Deleting the largest flow gave the largest individual score drop in all
213 multi-source cases. Across individual deletions the median drop was
39.2% of direct flow. Deleting the largest contributor removed 70 entrants
from the shortlist. Joint removal excluded another 78. The remaining
100 stayed on the shortlist after joint removal.

## When does the largest transfer predict the largest score drop?

Run `python -B S11/certify_top.py` from the extraction root. Add `--write`
to regenerate the two tables below. The script also checks a five-node
counterexample by rational arithmetic. Supplementary pages 11–12 derive
the bounds. A unique largest drop refers to the recipient's score.
Crossing the shortlist cutoff also depends on the other candidates.

* `S11_top_candidates.csv` gives each of 213 entrants with at least two
  positive inputs, the leading source and the ratio of the two largest
  incoming transfers. The threshold depends on the number of positive
  inputs. A positive interval_gap means the lower bound on the leading
  edge's drop exceeds every competing upper bound.
* `S11_top_edges.csv` gives the 1,142 incoming edges of these entrants.
  The baseline error allowance is the largest absolute gradient entry
  plus 1e-12. The two residual extrema refer to the deletion objective
  at a trial fit using the original active edges, excluding the deleted one.
  The residuals give bounds for the actual drop even if edge activity changes.

Both checks use the original graph and scores. The program loads the
full deletion results only after computing the bounds. The ratio check
certified 182 cases and the residual check 205, including all 182.
The other eight were resolved by the full refits recorded in S11_edges.csv.

## Single-edge retention test

Run **python -B S11/margins.py** to verify S11_margins.csv and **python -B S11/margins.py --write** to regenerate it. For a fixed pool and quota k, first_excluded is the equilibrium score at rank k + 1. The baseline_margin column gives the recipient's original score minus that value. A single deletion preserves selection whenever the margin exceeds twice_transfer plus the numerical tolerance. The column certified_retained records whether this sufficient condition holds. The out column records the actual result after refitting. A false certificate flag leaves the outcome open.

The same script verifies the expected number of exits when one positive incoming edge is drawn uniformly per entrant with at least two such edges. It adds the fraction of individual deletions that displaced the recipient within each of these 213 cases. The expected total of 32.154 uses exact enumeration. No random draws are involved. The strongest-edge comparison is descriptive and uses the same data.

## Local retention certificates and Figure 2

`check_attribution.py` reconstructs entrants and bounds from the original S2 scores and graphs before reading the refits. The runner and EdgeTool use identical copies of [retention.py](retention.py). The local test bounds the recipient's loss and the largest possible gain of a previously excluded competitor. A margin above their sum, including numerical allowances, guarantees retention at the fixed quota.

**S11_local.csv** contains one row per active incoming edge. Join it to `S11_edges.csv` by `study`, `context`, `gene` and `source`.

| Fields | Meaning |
| --- | --- |
| `active`, `source_input`, `flow0`, `gap` | Number of active inputs at the recipient, initial score of the source, original transfer and margin over the first excluded candidate. |
| `original`, `count_only`, `local` | Retention under the Basic, Input count and Local tests of [Figure 2e](../../figures/current/Figure_2/README.md). Each flag means that the corresponding bound certifies retention. |
| `drop_bound`, `local_limit` | Upper bound on the recipient's score loss and the combined allowance for that loss and competitor gain. |

[Figure 2](../../figures/current/Figure_2/plot.py) shows rank gains and score changes (a), original transfers and actual score drops (b), the first successful check for each entrant (c), source choice by initial score or transfer (d), three retention tests and full refits (e) and single or joint deletion outcomes by entrant (f). The local test certifies 979 of 994 retentions. EdgeTool refits the remaining 188 cases in membership-only mode. See the [reproduction guide](../../REPRODUCIBILITY.md) for the plot command and [timing protocol](S11_timing.md) for the four paired runs.

## One-way edge switches and the shortlist cutoff

From the extraction root, run `python -B S11/check_switches.py`. The command reads the S2 graph, input scores and original solver, repeats all 1,167 single-edge deletions in S11_edges.csv and checks every row of switch_audit.csv. The script finds S2-S6 in either archive layout. Use `--source PATH_TO_S2-S6` to point to another copy that includes ranking.py. Add `--write` to rebuild switch_audit.csv. The script uses NumPy, pandas, SciPy and threadpoolctl.

For each deletion we compared a Sherman–Morrison update with the original active set held fixed against a full refit of the one-sided objective. Both use the original pool, quota and tie rule. A switch counts when a surviving one-way edge changes activity and the absolute source–target score gap exceeds 1e-9 at both equilibria. This definition excludes the removed edge and arrows with a reciprocal partner. The 464 deletions with a switch include 16 in yeast and 448 in ProCan. The local test certified retention directly in 338 of these cases.

The fixed-set update and the full refit gave different recipient ranks in 30 cases. Two differences affected selection at the cutoff of 93. After removing GGCT → NAPG in breast models or VIM → SET in CNS/brain models, the update placed the recipient 94th and the full refit placed it 93rd. Both went to refitting under the local rule. Newly active inputs were NAPA → NAPG and ATP6AP1 → SET plus BPNT1 → SET, respectively.

| Fields in switch_audit.csv | Meaning |
| --- | --- |
| `study`, `ctx`, `gene_id`, `source_id` | The deletion key, matching study, context, gene and source in S11_edges.csv. |
| `gene`, `j`, `quota`, `original_rank` | Recipient and source symbols, fixed quota and recipient rank before deletion. |
| `n`, `paired`, `f` | Number of active inputs at the recipient, reciprocal partner of the removed arrow (yes/no) and its original transfer. |
| `change`, `unidir`, `clear` | Any activity change among surviving arrows, any change on a surviving one-way arrow, and a one-way change meeting the gap tolerance. The article counts rows where clear is true. |
| `nclear`, `on`, `off` | Numbers of qualifying switches, activations and deactivations across the graph. |
| `activated_inputs` | IDs of newly active one-way sources at the recipient meeting the same gap tolerance, separated by a vertical bar. Blank means none. |
| `sm`, `rank`, `exit` | Recipient rank under the fixed-set update, rank under the full refit and exit under the full refit. |
| `rankmiss`, `exitmiss` | Disagreement between those two ranks and disagreement on membership, respectively. |
| `targeterr`, `maxerr` | Absolute score error of the update at the recipient and maximum absolute score error over all nodes. |
| `local` | Retention certified from the original fit, taken from S11_local.csv. False calls for a refit. |
| `rl`, `rld` | Pre-deletion recipient rank and 0.1 times the source minus recipient score gap on the undirected union (RL). |
| `rlrev`, `rlsingle` | One-way arrows with RL score gap below −1e-9 and total one-way arrows, repeated for each query in the context. |
