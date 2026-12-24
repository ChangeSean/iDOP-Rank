# Verification targets

The example uses 160 samples and 24 synthetic nodes. With the bundled inputs it gives 116 directed edges and selects three hubs and two low-degree candidates.

## Matched simulation benchmark

The independent test consists of 8,000 networks with two supplementary places each. iDOP-Rank selected 3,966 true low-degree knockout hits. Among them, 3,763 were outside both degree and ordinary PageRank lists, allowing favourable ties. This second count is the endpoint of Figure 2e. Transfer retained 3,441 such hits, added 322 and displaced 271. The counts below use the same inferred pool and input per network.

| Comparator | Complementary hits | Difference | Gain per 200 places | Pointwise 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Input | 3,712 | +51 | +0.64 | 0.11 to 1.16 |
| Personalized PageRank | 3,621 | +142 | +1.78 | 1.06 to 2.49 |
| Regularized Laplacian | 3,758 | +5 | +0.06 | −0.19 to 0.33 |

The exploratory bootstrap resamples whole networks with replacement 10,000 times, with seed 1989. Both nominations and all methods stay together in each draw. The intervals are pointwise. Figure 2f uses all true low-degree hits.

## Other checks

The yeast and cancer analyses use the same eligibility rules as their matching table folders. S4_complementary.csv gives both the counts and the matched identities. The yeast graph has 1,576 nodes and 46,316 arrows. The human graph has 1,822 nodes and 42,542 arrows. The two studies use different perturbation criteria. The S9 checker validates 1,920 screening rows, 4,000 repeat rows and 8,000 confirmation rows. At full edge pairing both nominees agree with regularized Laplacian smoothing on every Tree confirmation network.
