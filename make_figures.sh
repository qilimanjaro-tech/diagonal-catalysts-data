#!/bin/sh
# Regenerates every quantitative figure and table of the paper from the data in data/ (no simulation; about a minute).
# Figures go to output/ (compare with the manuscript versions in figures/); text summaries go to output/ as well.
# Tables are rewritten in data/results_n20/ (paper20_tables.*, conn_table.csv, *_unit_peak_frobenius.*).
set -e
cd "$(dirname "$0")"
P=scripts/plotting; R=data/results_n20; M=data/results_n1024
mkdir -p output output/_fig3_inputs
# Fig. 3: statics at n = 20 and n = 1024
cp $R/paper20_statics_fig_k3.npz $M/ref_profile_k3.npz $M/manifold_relax.csv output/_fig3_inputs/
python3 $P/paper20_fig_statics.py output/_fig3_inputs output/fig_statics_n20_n1024.pdf
# Fig. 4: ramp to H_P + lam C by strength and sweep time
python3 $P/paper20_fig_lam.py $R output/fig_lam_heatmap_3reg_n20.pdf
python3 $P/paper20_lam_summary.py $R > output/fig4_summary.txt          # numbers quoted in the text for Fig. 4
# Fig. 5: probability redistribution
python3 $P/paper20_fig_results.py $R output/fig_results_3reg_combined_n20.pdf
# Figs. S1-S8: per-instance scatter plots
python3 $P/paper20_fig_scatter.py $R output
# Fig. S9: catalyst-to-problem Frobenius-norm ratio
python3 $P/plot_frobenius.py $R output/fig_unit_peak_frobenius_ratio.pdf
# Tables S1, S2 and the pulse numbers quoted in the text
python3 $P/paper20_tables.py > output/tables_summary.txt
# Table 1: connectivity dependence
python3 $P/conn_table.py > output/table1_connectivity.txt
rm -rf output/_fig3_inputs
echo "done: figures in output/"
