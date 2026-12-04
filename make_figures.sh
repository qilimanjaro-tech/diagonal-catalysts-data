#!/bin/sh
# Regenerates the figures and tables of the revised manuscript from the data in this bundle (no simulation; about a minute).
# Output: figures/ (compare with figures_reference/), results_paper20/paper20_tables.md, results_paper20/conn_table.csv,
# results_paper20/*_unit_peak_frobenius.*
set -e
cd "$(dirname "$0")"
mkdir -p figures _fig3_inputs
# Fig. 3: statics at n = 20 and n = 1024
cp results_paper20/paper20_statics_fig_k3.npz results_manifold/ref_profile_k3.npz results_manifold/manifold_relax.csv _fig3_inputs/
python3 paper20_fig_statics.py _fig3_inputs figures/fig_statics_n20_n1024.pdf
# Fig. 4: ramp to H_P + lam C by strength and sweep time
python3 paper20_lam_summary.py results_paper20 figures/fig_lam_heatmap_3reg_n20.pdf abs > figures/fig4_summary.txt
# Fig. 5: probability redistribution
python3 paper20_fig_results.py results_paper20 figures/fig_results_3reg_combined_n20.pdf
# Figs. S1-S8: per-instance scatter plots
python3 paper20_fig_scatter.py results_paper20 figures
# Tables S1, S2 and the pulse numbers quoted in the text
python3 paper20_tables.py > figures/tables_summary.txt
# Table 1 (connectivity dependence)
python3 conn_table.py > figures/table1_connectivity.txt
# Fig. S9: catalyst-to-problem Frobenius-norm ratio (unchanged from the original submission)
python3 plot_frobenius.py results_paper20 figures/fig_unit_peak_frobenius_ratio.pdf
echo "done: figures in figures/"
