# Figure 3a–c. Four displayed settings and the independent repeat

## Origin of the settings

The original exploratory search considered 13 combinations of network structure and reporter placement. For each graph source, the selection statistic was the smaller of the two gains over PPR and RL. The largest value across the full search identified the supplied Tree network with terminal reporters and the inferred Modular network with reporters sampled across the graph. The field minimum gives this statistic for the displayed cells. S9_selected.json carries the original two choices into the independent repeat.

## Generating networks

Every network had 80 nodes and 240 directed edges, with no self-loops. The Modular, Fan-in and Fan-out generators began with a spanning cycle. We drew the remaining arrows without replacement, with the following relative sampling weights.

| Display name | Code | Random stream ID | Sampling rule |
| --- | --- | --- | --- |
| Modular | modular | 2 | Four groups of 20 nodes. Within-group arrows had five times the weight of between-group arrows. |
| Fan-in | fan_in | 4 | Arrows entering eight designated nodes had ten times the weight of other arrows. |
| Fan-out | fan_out | 3 | Arrows leaving eight designated nodes had ten times the weight of other arrows. |
| Tree | narrow | 7 | Arrows linked successive layers of 30, 22, 16 and 12 nodes. Each node beyond layer one received a parent before the other edges were sampled. Multiple parents were possible. |

The stream IDs preserve the original draws after subsetting. Each graph starts with NumPy SeedSequence([114143, seed, stream ID]) and four child streams for edges, network parameters, measurements for inference and measurements for the contrast. Tree uses eight reporters drawn uniformly from the last layer. The other settings use eight reporters drawn uniformly from the entire graph. Ten additional nodes receive the pulse.

## Endpoint and comparisons

We ranked the 72 nonreporters by simulated knockout effect. A hit had a positive effect among the eight largest and total degree at or below the median in the generating network. For each graph source, we reserved six hubs, retained eligible nodes at or below that graph's median total degree and selected two nominees. The supplied graph used the generating arrows. The inferred graph used single-window iDOP selection on a separate 120-specimen sample. The same source defined the pool and scoring graph in each comparison. Initial scores used the absolute change in mean abundance relative to the control mean in 24 exposed and 24 control specimens. Transfer and RL used unit edges and λ = 0.1, and PPR used damping 0.85.

The screen used seeds 200000–200239 for each displayed setting. The independent repeat used seeds 210000–211999 for each frozen setting in its selected regime. Seed 210000 supplies the example graphs in panel b. The repeat also compares with the initial score alone.
