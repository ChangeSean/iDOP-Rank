# Source checks for the empirical studies

The [manifest](Source_manifest.csv) identifies the source files and checksums. The two scripts here are also distributed in the supplement. To run them, use the extracted `inputs/` folder, which contains the two aggregate tables needed by the checks. The original observations remain with their providers.

The supplementary files accompany the yeast and cancer analyses in Figures 3 and 4 and Tables S2–S6. The two compressed CSV files contain aggregate statistics and gene annotations. The scripts read inputs locally and do not write participant-level data.

## Recheck the archived results

Run the commands in the inputs folder of the extracted data ZIP. Replace the argument to `--s2` with the directory containing `S2_nodes.csv` and `S2_phenotypes.csv`. In the supplementary data archive, that directory is `Tables/S2-S6` relative to the extraction root. In the flat tables archive, it is `S2-S6`.

```sh
python -m pip install numpy pandas "scipy>=1.11" openpyxl
python -B check_inputs.py
python -B check_inputs.py --s2 /path/to/S2-S6
```

The first check repeats the Benjamini–Hochberg correction separately in each lineage. The second also compares the full set of evaluable genes, counts, degree and hit flags against S2, verifies its low-degree hit statistics and checks the identity of the qualifying entrant. The checks were run with Python 3.13.1, NumPy 2.5.0, pandas 3.0.3, SciPy 1.18.0 and openpyxl 3.1.5.

### Screening table

`ProCan_32022_tests.csv.gz` has one row per lineage and gene. The 18 lineages each contain 1,779 evaluable genes before degree filtering.

| Field | Definition |
|---|---|
| `lineage`, `gene` | Focal lineage and human gene symbol |
| `n_focal`, `n_other` | Independent patient origins with an available gene effect inside the lineage and among the remaining lineages |
| `median_focal`, `median_other`, `focal_minus_other` | Two median Chronos gene effects and their signed difference |
| `P_raw` | One-sided asymptotic Mann–Whitney test for lower gene effects in the focal group |
| `P_adjusted_BH_within_lineage` | BH-adjusted P across the 1,779 genes of the focal lineage |
| `screen_hit` | Focal median ≤ −0.5, difference ≤ −0.2 and adjusted P < 0.05 |
| `low_degree` | Total degree at or below the full median in the inferred ProCan graph |

Of 32,022 tests, 185 met the screen criterion and 83 were also low-degree. These 83 correspond to the ProCan rows in `S2_phenotypes.csv`. Of the 242 protein–lineage pairs newly shortlisted after score transfer, CRKL in head and neck models met the screen criterion.

## Reconstruct inputs from the source files

[Source_manifest.csv](Source_manifest.csv) gives the eight source files, their expected names, sizes and SHA-256 checksums. Follow the links below and save the files together using the filenames in the manifest. Supply an independently obtained copy of each source under its applicable terms.

| Resource | Input used |
|---|---|
| [Muenzner et al. 2024](https://doi.org/10.1038/s41586-024-07442-9) | Supplementary workbook `41586_2024_7442_MOESM3_ESM.xlsx`. SI Tables 1, 3 and 7 supply annotations, unfilled protein abundances and integrated cohort membership. SI Table 2 describes cultivation and is ancillary metadata. |
| [Dodgson et al. 2016](https://academic.oup.com/genetics/article/202/4/1395/5930168#supplementary-data) | Table S2, `Sheet1`, saved as `table_s2.xlsx`. Use disomes I, V, IX, XII and XVI. |
| [Saccharomyces Genome Database](https://downloads.yeastgenome.org/curation/chromosomal_feature/SGD_features.tab) | `SGD_features.tab`, open reading frame annotations and chromosome checks. [Engel et al. 2025](https://doi.org/10.1093/genetics/iyae185). |
| [Gonçalves et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9387775/) | Table S1, `mmc2.xlsx`, sheet `Cell line level sample info`. Table S2, `mmc3.xlsx`, sheet `Prot matrix excl single-peptide`. |
| [HGNC complete set](https://www.genenames.org/download/archive/) | Tab-separated complete set, `hgnc_complete_set.txt`. Use approved symbols, UniProt accessions and Entrez identifiers. [Seal et al. 2026](https://doi.org/10.1093/nar/gkaf1229). |
| [DepMap 23Q4 Public v1](https://doi.org/10.25452/figshare.plus.24667905.v1) | `Model.csv`, saved as `Model_23Q4.csv` for cell line and lineage annotations. |
| [DepMap 24Q4 Public v1](https://doi.org/10.25452/figshare.plus.27993248.v1) | `CRISPRGeneEffect.csv` for Chronos gene effects. |

The two annotation downloads change over time. Their checksums identify the copies used. If these exact snapshots are available, run the full check.

```sh
python -B replay_sources.py --raw /path/to/sources --s2 /path/to/S2-S6
```

If the annotation snapshots differ, use the six other inputs and the archived mapping. This mode skips the original SGD and HGNC checks. It still verifies source checksums for all six other files, matches yeast systematic names directly and uses the archived human crosswalk.

```sh
python -B replay_sources.py --raw /path/to/sources --s2 /path/to/S2-S6 --frozen-mapping
```

### Scope of the source check

- For the yeast contrast, use observed abundances in the integrated cohort. Exclude each protein's chromosome imbalances and combine lineage and ploidy strata represented in both groups, weighting by nA × nB / (nA + nB). A total of 475 strains contribute to at least one contrast. Require two finite replicate scores for each included disome, excluding the chromosome of the deletion. A negative interaction has a mean below −0.1 and at least two negative replicates. A hit has at least three negative interactions among at least four evaluable disomes.
- For ProCan, match cell lines by Sanger model identifier after requiring unique identifiers and checking Broad identifiers where present. Exclude patient origins linked to any ProCan sample through Sanger, Broad or CCLE identifiers from the knockout cohort. Aggregate each assay by the median within patient origin. The proteome and CRISPR panels contain 933 and 499 distinct origins, respectively.
- `ProCan_mapping.csv.gz` records the 6,674 unambiguous mappings before protein coverage filtering. Its fields contain the protein matrix column (`input`), first UniProt accession (`accession`), approved gene symbol (`symbol`) and Entrez identifier (`entrez_id`). Drop ambiguous accessions, repeated symbols and repeated Entrez identifiers. Keep variable proteins with at least 90% observed values. The 1,822 retained proteins define the proteomic panel. For each group contrast, take means on the original scale using observed values.
- The source check rebuilds group contrasts and raw screen tests and compares them with S2 and the archived testing table. It does not reconstruct LASSO networks or sample-level bootstrap distributions. Network edges and ranking checks are supplied separately in S2–S6.
