# Table S10. Matched rankings with normalization and degree correction

Two descriptive measures summarize the same two supplementary nominations.
`all` counts true low-degree knockout hits. On the inferred Modular graph,
`complementary` counts the subset missed by both degree and ordinary
PageRank. The empirical tables report both counts and the corresponding
screen-hit identities separately for yeast and ProCan.

Use the scripts with the data archive supplied with the same manuscript. For tables downloaded with the earlier labels, [the previous checkout](https://github.com/ChangeSean/iDOP-Rank/tree/56d56eeef6ea3b26c01db7ec6c8bf4da138ebc7b) retains the matching column names. The scores and ranks agree across the two archives.

## Pairwise hit overlap

`Hit_overlap.csv` gives the symmetric 8 × 8 matrix of Jaccard coefficients
for the inferred Modular pool. For each method, keep the nominations
marked in the `truth` mask of `S10_modular_picks.npz`. Identify each
hit by its seed and node ID. For each pair of methods, divide the number
of shared hits by the size of their union. The diagonal equals one.
The Modular replay writes eight decimal places. The checker independently
reconstructs the matrix from binary hit indicators.

## Run the checks or reproduce the tables

Start in the directory containing **S10**. Keep S1, S2-S6, S8 and S9
together. Use Python with assertions enabled and the package versions in
S8/requirements.txt, which match S9/requirements.txt. All analyses run
offline once the dependencies are installed.

**Read-only verification.** The same command detects either layout.

~~~sh
python -B S10/check_S10.py
~~~

The checker reads the seven supplied S10 data files without building caches.
It checks the stored selections against S1, S8 and S9 for the original
methods, recounts all simulation hits and paired intervals, and reconstructs
all empirical summaries from individual records. It checks the four original
empirical rankings against S2 and independently iterates the four additional
methods for every empirical context and 50 sampled simulation graphs.
`--quick` reduces the simulation sample to 10 graphs. Both modes include
the supplied Tree graph with the most isolates.

**Replay.** The first two scripts restore the original networks and inputs
from archived seeds and check them against the original tables. These
temporary cache files can be reused. The third script reads the original
four rankings and computes the four additional rankings. The final
command verifies the seven regenerated files in `replay/results`. Choose
the commands for the extracted layout.

### Layout A — S10 alongside S1, S2-S6, S8 and S9

~~~sh
python -m pip install -r S8/requirements.txt
python -B S10/cache.py --tables . --output replay/simulation_cache.npz --workers 4
python -B S10/tree_cache.py --tables . --output replay/tree_cache.npz --workers 4
python -B S10/new_controls.py --tables . --cache replay --out replay/results
python -B S10/check_S10.py --results replay/results
~~~

### Layout B — S10 alongside Tables, which contains S1, S2-S6, S8 and S9

~~~sh
python -m pip install -r Tables/S8/requirements.txt
python -B S10/cache.py --tables Tables --output replay/simulation_cache.npz --workers 4
python -B S10/tree_cache.py --tables Tables --output replay/tree_cache.npz --workers 4
python -B S10/new_controls.py --tables Tables --cache replay --out replay/results
python -B S10/check_S10.py --results replay/results
~~~

To replay one panel, append `--panel empirical`, `--panel modular` or
`--panel tree` to the `new_controls.py` command. The empirical panel uses
S2 directly. Each simulation panel uses only its own cache. The checker
expects all seven output files in the selected results directory.

## Networks and selection

Each series contains 8,000 networks of 80 nodes. The six reserved hubs
are excluded from both measures. A method scores the full network and
selects two distinct candidates from the remaining nonreporters with
total in-degree plus out-degree at or below the full-graph median.
Exact score ties use the SHA-256 digest of the node label (e.g. `g024`)
in simulations and the gene identifier in empirical data, in ascending order.

- **Modular** uses S1 and S8 test seeds 110000–117999. The inferred graph
  fixes the hubs and eligible pool for both scoring graphs.
- **Tree** uses S9 confirmation seeds 220000–227999 with terminal
  reporters. Each graph defines its own hubs and eligible pool.
- **Truth** uses the eight largest knockout effects among 72 nonreporters,
  restricted to nodes at or below the median total degree in the generating
  graph. S9 also excludes zero effects. Truth stays fixed within a seed.
- **Complementary** uses S1's `inferred_outside_both` mask. A node must
  fall outside the top two by degree and outside the top two by ordinary
  PageRank within the inferred pool. A tie for second counts as inclusion.
  The mask applies after selection, without refilling places.

The replay caches store `seed`, the inferred and generating adjacency
arrays `A` and `G` in network, target, source order, and the unnormalized
input `p`. The Tree cache also contains nonreporter eligibility `can` and
the Boolean `truth` mask. S8 supplies the Modular truth and pool.

## Rankings and isolation

Input ranks the absolute change in mean abundance relative to the control
mean. Write `q = p / sum(p)` for the continuous prior. The original methods
are Input, iDOP-Rank with unit arrows and penalty 0.1, personalized PageRank
(PPR) with damping 0.85 on the directed graph, and regularized Laplacian
smoothing (RL) with penalty 0.1 on the unweighted undirected union.

For the four additional methods, form a binary symmetric union of arrows.
Reciprocal arrows yield one edge. Let `d` be its degree vector. Add a
unit self-transition only at isolated nodes to obtain `W`. Define
`D = diag(max(d, 1))`, `S = D^(-1/2) W D^(-1/2)` and `K = W D^(-1)`.
The self-transition preserves the input at each isolate for nRL, NP and
RWR. The original degree there remains zero for eligibility and DADA.

| Column | Score or ranking rule |
|---|---|
| nRL | Normalized RL solves `[I + 0.1(I − S)] x = q`. |
| NP | Network propagation solves `x = 0.7 S x + 0.3 q`. |
| RWR | Random walk with restart solves `x = 0.7 K x + 0.3 q`. |
| DADA | Combine the RWR rank with the internal centrality-adjusted rank obtained by sorting `log(x_i / π_i)` in descending order. Above the full-graph mean of `d`, use the RWR rank first. Otherwise use the adjusted rank first. Break ties with the unused rank, then the node identifier rule. |

For a node in component C of a graph with n nodes, the zero-restart
reference mass is `π_i = (size(C)/n) D_ii / sum_{j in C} D_jj`.
This allocates the initial uniform mass of each component in proportion
to degree. Each isolate retains mass `1/n`. DADA uses the candidate-degree rule with the continuous prior `q` and combines one-based
ranks within the eligible pool. The continuous input replaces disease
priors in the propagation and degree-adjustment comparisons. The rules
follow [Vanunu et al. (2010), Eqs. 1–2](https://doi.org/10.1371/journal.pcbi.1000641)
and [Erten et al. (2011), Eqs. 1–4](https://doi.org/10.1186/1756-0381-4-19).

## Simulation files and paired statistics

`S10_modular_picks.npz` and `S10_tree_picks.npz` contain the following arrays.

| Field | Meaning |
|---|---|
| `seed`, `methods` | Trial identifiers and method order along the second axis of the nominations. |
| `truth` | Boolean true low-degree hits by trial and node. |
| `outside_both` | Modular only. Boolean mask for nominations outside both topology lists, by trial and node. |
| `inferred_ids`, `supplied_ids` | Two ordered zero-based node indices per trial and method, with shape 8000 × 8 × 2. |
| `inferred_components`, `supplied_components` | Counts of connected components of the undirected union, including isolates. |
| `inferred_isolates`, `supplied_isolates` | Counts of nodes with zero degree before self-transitions. |

`S10_modular.csv` and `S10_tree.csv` have one row per `panel` (series
and graph source), `endpoint` and `method`. Each row uses 16,000 `places`.
`hits` is the total count and `per_200` equals 200 × hits / places.
`difference` is the iDOP-Rank total minus the named method's total.
`gain_per_200` scales that difference to 200 places. `more`, `fewer`
and `ties` count networks with a positive, negative or zero paired difference.

Each of 10,000 draws resamples 8,000 complete networks with replacement,
keeping both nominations and all methods together. NumPy's
`default_rng(1989)` restarts for each panel and endpoint.
`pointwise_lo` and `pointwise_hi` are the 2.5th and 97.5th percentiles
of the paired gain per 200 places. These exploratory intervals are
pointwise, without multiplicity adjustment. CSV estimates use six
significant digits.

## Empirical files

`S10_empirical_ranks.csv.gz` contains one row per evaluable low-degree
protein in each context. `study`, `context`, `gene` and `symbol` identify
the record in S2. `hit` is the independent S2 screen label. Yeast hits
have negative interactions in at least three of at least four evaluable
disomes. ProCan hits have a focal Chronos median at or below −0.5, a
focal-minus-other median difference at or below −0.2 and a within-lineage
adjusted P value below 0.05.

Each method column gives a one-based rank in the same pool. The `quota`
is 10% rounded up, giving 47 of 461 yeast proteins and 93 of 927 proteins
in each of 18 ProCan lineages. `degree_best` and `pagerank_best` give
the best positions in tied groups. `outside_both` is true when both
positions exceed the quota.

`S10_empirical.csv` lists `places`, `hits` and the `complementary` subset
for each `study`, `context` and `method`. The corresponding identities
appear in `names` and `outside_ids` as context / symbol pairs separated
by vertical bars. An empty field means zero hits. `All` sums the contexts
within a study, counting each protein–lineage pair separately.
