# Reproducing the analysis

Use a dedicated environment. The tested versions are listed in [VALIDATION.md](VALIDATION.md). The root `requirements.txt` installs the analysis dependencies. The exact environment for the robustness scripts, including the plotting library, is in `robustness/requirements.txt`.

## Check the source and run the synthetic example

~~~sh
python -m pip install -r requirements.txt
python workflow.py verify
python workflow.py demo --out recomputed/demo
~~~

The verification command checks the repository manifest, compares the source files against the supplement hashes and runs the regression tests. The demo uses only `example/`. Choose a fresh output directory for each run.

## Recompute the reported tables

Obtain the original `iDOP_supplement.zip` distributed with the manuscript and place it one directory above the repository, or supply its actual path. Keep it zipped. This command runs without network access.

~~~sh
python workflow.py reproduce --supplement ../iDOP_supplement.zip --out recomputed/paper
~~~

The workflow checks the archive digest in [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json) and the 64 internal file digests. It stages the relevant data and reference tables in a temporary directory, copies the local analysis scripts there and keeps new outputs separate. The original ZIP stays unchanged. The check accepts the exact manuscript archive, so recompressing the inputs changes the expected digest.

| Directory in the output | Starting point | Check |
| --- | --- | --- |
| `mini_graph/`, `mini_list/` | Processed abundance matrix for a subset of 32 yeast proteins | Infer a small graph and select six hubs and two low-degree proteins |
| `yeast/` | Archived 1,576-node graph and initial scores with eligibility flags | Compare all three nomination outputs with the archive |
| `tables/`, S1 | Saved simulated graphs and node records | Recompute the 100-network benchmark |
| `tables/`, S2–S6 | Saved graph edges, scores, screen summaries and null arrays | Recompute comparisons in yeast and human cell lines |
| `tables/`, S7 | Stored network-level simulation outcomes | Rebuild the 27-setting robustness summary |

The 32-protein example fits a new graph on that subset. The full study comparisons start from derived inputs. Raw-data preprocessing and generation of the full set of simulation draws are outside this command. For the separate simulation grid and Supplementary Figure S1, see `robustness/README.md` inside the original supplement. `DICTIONARY.md` there describes source datasets, inclusion criteria and fields.

The archived scripts retain their original paths and command-line defaults. Use `workflow.py` for the checks above. For a separate ranking job, supply `--edges`, `--prior`, `--hubs` and `--low` to `nominate.py` as shown in [README.md](README.md).
