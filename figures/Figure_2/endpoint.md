# Table S1. Paired comparisons of complementary hits

This exploratory analysis uses the 8,000 existing test networks, with two supplementary places per network. The six fixed hubs contribute no hits. All four rankings use the same inferred candidate pool. Input ranks by absolute change relative to the control mean. iDOP-Rank, personalized PageRank (PPR) and regularized Laplacian smoothing (RL) use this same input.

## Which hits count?

The eight largest simulated knockout effects among the 72 nonreporter nodes define the hit set. A **true low-degree hit** also has total degree at or below the median across all 80 nodes in the generating graph. A **complementary hit** additionally falls outside the first two places by both degree and ordinary PageRank in the inferred candidate pool. A tie for second place counts as inclusion in the corresponding topology list. The same exclusion applies to all four methods.

The script matches each node by network seed and node identifier. It reconstructs generating degrees from each original seed and intersects the low-degree set with the archived identifiers of the eight strongest knockout hits. It reads the candidate pool, tie-aware exclusion and nominations from S1_networks.csv and S1_transfer_pairs.csv, then checks the retained, added and displaced counts against S1_transfer_summary.csv.

## Interpreting the table

In S1_complementary_pairs.csv, difference is the number of complementary hits for iDOP-Rank minus the number for the comparator. The per_200 column expresses this difference per 200 supplementary places. The networks_more and networks_fewer columns count networks with a positive or negative difference. The remaining networks are ties.

Each of 10,000 bootstrap draws resamples 8,000 complete networks with replacement, preserving both places and all rankings together. NumPy's default_rng uses seed 1989. The interval bounds are the 2.5th and 97.5th percentiles of each paired difference per 200 places. These exploratory 95% intervals are pointwise, with no adjustment for multiple comparisons.

Relative to Input, iDOP-Rank retained 3,441 complementary hits, added 322 and displaced 271. RL also recovered 294 of the added hits and PPR recovered 93. These counts overlap. Both methods missed 23 of the added hits and 109 of the displaced hits.

## Reproduction

Run the first command from the extracted S1 folder with Python 3, NumPy and pandas to verify the supplied table. The second command regenerates only S1_complementary_pairs.csv and verifies it.

~~~sh
python -B check_complementary.py
python -B check_complementary.py --write
~~~
