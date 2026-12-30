# Verification targets

The example uses 160 samples and 24 synthetic nodes. With the bundled inputs it gives 116 directed edges and selects three hubs and two low-degree candidates.

## Edge attribution in Figure 2 and Table S11

There are 248 new nominations across yeast and ProCan. Ten have zero active inputs. Removing the largest active input displaced 68 of 213 with multiple inputs and 2 of 25 with a single input. These 70 exits, the 78 exits seen only after joint deletion and the 100 retained nominations partition the 248 entrants.

For the 213 entrants with multiple active inputs, the fixed ratio above 1.1175 identifies 181 cases. The count-dependent threshold in Figure 2c identifies 182. Residual bounds identify 205, including these 182. Full refitting resolves the other eight. Each dot is coloured by the first successful step, giving 182, +23 and +8. The largest incoming transfer produced the largest score drop in all 213 cases. The counterexample in the verification script shows why this observation cannot be assumed for a new graph.

Figure 2d chooses one active edge per entrant. Choosing the highest initial score of the source identified 160 maximum drops and 62 shortlist exits. Choosing the largest transfer identified 213 maximum drops and 68 exits. Uniform choice gives 32.154 expected exits by exact enumeration.

Figure 2e covers 1,167 individual deletions. Full refits give 994 retentions and 173 exits. The [three tests](figures/current/Figure_2/README.md) use the original graph and scores. Each row includes all cases certified by the preceding tests.

| Retention criterion | Certified | Unresolved |
| --- | ---: | ---: |
| Basic | 629 | 538 |
| Input count | 880 | 287 |
| Local | 979 | 188 |

All 979 locally certified cases retained the recipient. Refitting the remaining 188 gave 15 retentions and all 173 exits. The optional [timing experiment](checks/S11/S11_timing.md) compares all 1,167 membership decisions between the two procedures. Wall time varies by machine.

## One-way switches after a single deletion

Of 1,167 refits, 464 changed the activity of at least one surviving one-way edge, with 16 cases in yeast and 448 in ProCan. The local bound certified retention in 338 of these 464 cases. The fixed-active-set update differed from the full refit on 30 recipient ranks and two membership decisions. In both cases the quota was 93, the local test left the decision open and a full refit retained the recipient.

| Context | Removed edge | Original rank | Fixed-set rank | Refit rank | Newly active sources at the recipient |
| --- | --- | ---: | ---: | ---: | --- |
| Breast | GGCT → NAPG | 80 | 94 | 93 | NAPA |
| CNS/Brain | VIM → SET | 75 | 94 | 93 | ATP6AP1, BPNT1 |

See [the switch audit](checks/S11/check_switches.py) and filter `switch_audit.csv` on `exitmiss` for these two decisions.

## Matched simulation benchmark

The independent test consists of 8,000 networks with two supplementary places each. iDOP-Rank selected 3,966 true low-degree knockout hits. Among them, 3,763 were outside both degree and ordinary PageRank lists, allowing favourable ties. Figure 5d shows both counts. Transfer retained 3,441 such hits, added 322 and displaced 271. The counts below use the same inferred pool and input per network.

| Comparator | Complementary hits | Difference | Gain per 200 places | Pointwise 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Input | 3,712 | +51 | +0.64 | 0.11 to 1.16 |
| Personalized PageRank | 3,621 | +142 | +1.78 | 1.06 to 2.49 |
| Regularized Laplacian | 3,758 | +5 | +0.06 | −0.19 to 0.33 |

The exploratory bootstrap resamples whole networks with replacement 10,000 times, with seed 1989. Both nominations and all methods stay together in each draw. The intervals are pointwise. Figure 5f shows paired differences for both counts.

## Other checks

The yeast and cancer analyses use the same eligibility rules as their matching table folders. S4_complementary.csv gives both the counts and the matched identities. The yeast graph has 1,576 nodes and 46,316 arrows. The human graph has 1,822 nodes and 42,542 arrows. The two studies use different perturbation criteria. The S9 checker validates 1,920 screening rows, 4,000 repeat rows and 8,000 confirmation rows. At full edge pairing both nominees agree with regularized Laplacian smoothing on every Tree confirmation network.
