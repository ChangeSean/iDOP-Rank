# Figure 3. Yeast nominations at a fixed input

Run `python -B plot.py` with NumPy, pandas, Matplotlib and Arial installed. The five CSV files are sufficient to generate the vector PDF and preview.

- nodes.csv contains the yeast records from S2_nodes.csv, with the community labels and fixed display coordinates of the full yeast network. The graph contains all 1576 proteins.
- edges.csv gives the 46 316 directed edges from S2_edges_yeast.csv. Lines in panel a omit arrowheads at this scale. Panel e shows direction explicitly.
- rfs1_edges.csv contains the positive RFS1 transfers from S5_transfers.csv. The denominator of each percentage is the sum of all transfers on the corresponding side, including edges omitted from the plot.
- rfs1_removal.csv gives scores, ranks and inflow shares from S5_edge_removal.csv. The final condition removes both incoming edges together.
- disomes.csv gives mean deletion interactions and original screen calls for the nine plotted genes from S5_disomes.csv. The SSA1 locus is on chromosome I, so the corresponding cell is excluded.
- Supplementary S5_yeast_transfer.csv reports the 53 proteins in either top-47 list. The two ranking columns refer to the same relative input before and after transfer. An entry has relative_input_rank above 47 and idop_rank_position at most 47. The complementary condition defines an exit. All remaining rows are retained. The 53 records comprise 41 retained, six entered and six exited.
