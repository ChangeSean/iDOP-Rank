# Data sources and permissions

The MIT licence covers the original iDOP-Rank software and its documentation. Third-party software, input data and database records retain their own terms. The manuscript and its supplementary data are distributed separately. The examples and simulated benchmark records in this repository contain no observations from study participants.

[Source manifest](sources/Source_manifest.csv) gives filenames, worksheets, links and the SHA-256 digest of each input used for this analysis. A digest identifies the local copy downloaded for the study. It does not indicate a release date for a continuously updated database.

| Source | Material used |
| --- | --- |
| [Muenzner et al. (2024)](https://doi.org/10.1038/s41586-024-07442-9) | SI Tables 1, 3 and 7 for annotations, non-imputed yeast proteomes and cohort membership. SI Table 2 supplied harvest metadata. |
| [Dodgson et al. (2016)](https://doi.org/10.1534/genetics.115.185660) | Table S2, yeast disome deletion screen |
| [Saccharomyces Genome Database](https://downloads.yeastgenome.org/curation/chromosomal_feature/SGD_features.tab) | SGD_features.tab, yeast ORF annotations |
| [Gonçalves et al. (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9387775/) | Tables S1 and S2, ProCan cell line annotations and multi-peptide protein measurements |
| [HGNC complete set](https://www.genenames.org/download/archive/) | Approved symbols, UniProt accessions and Entrez IDs |
| [DepMap 23Q4](https://doi.org/10.25452/figshare.plus.24667905.v1) | Model.csv, cell line annotations |
| [DepMap 24Q4](https://doi.org/10.25452/figshare.plus.27993248.v1) | CRISPRGeneEffect.csv, Chronos gene effects |

The [source checks](sources/) accompany the inputs folder in the manuscript data archive. Obtain original files from the listed providers under their terms. No access credentials or individual patient or model records are distributed in this repository.
