#!/bin/sh
# Regenerates every quantitative figure and table of the paper from the data in data/ (no simulation; about a minute).
# Figures go to output/ (compare with the manuscript versions in figures/); text summaries go to output/ as well.
# Tables are rewritten in data/results_n20/ (paper20_tables.*, conn_table.csv, *_unit_peak_frobenius.*).
set -e
cd "$(dirname "$0")"
P=scripts/plotting; SIM=scripts/simulation; R=data/results_n20; M=data/results_n1024
mkdir -p output output/_fig3_inputs
# Fig. 3: statics at n = 20 and n = 1024
cp $R/paper20_statics_fig_k3.npz $M/ref_profile_k3.npz $M/manifold_relax.csv output/_fig3_inputs/
python3 $P/paper20_fig_statics.py output/_fig3_inputs output/fig_statics_n20_n1024.pdf
# Fig. 4: ramp to H_P + lam C by strength and sweep time
python3 $P/paper20_fig_lam.py $R output/fig_lam_heatmap_3reg_n20.pdf
python3 $P/paper20_lam_summary.py $R > output/fig4_summary.txt          # numbers quoted in Sections 3.2 and 3.3 (Fig. 4, displaced instances)
# Fig. 5: instantaneous spectrum and ground-state population along the ramp
python3 $SIM/spectra20_summary.py data/results_spectra20 output/_spectra20 > output/fig5_summary.txt   # numbers quoted in the text for Fig. 5
python3 $P/spectra20_fig_paper.py data/results_spectra20 output/fig_spectrum_ramp_3reg_n20.pdf 10
# Fig. 6: probability redistribution
python3 $P/paper20_fig_results.py $R output/fig_results_3reg_combined_n20.pdf
# Figs. S1-S5 of the Supplemental Material (S4 reads the per-instance Frobenius ratios written by plot_frobenius.py)
python3 $P/plot_frobenius.py $R
python3 $P/paper20_fig_supp_compact.py $R output
# Paired gains quoted in the main text and in the Supplemental Material, next to the published values
python3 $P/paper20_tables.py > output/tables_summary.txt
# Table 1: connectivity dependence
python3 $P/conn_table.py > output/table1_connectivity.txt
# Fig. R1 of the response to the referees: pulse with local fields (supports Section 4 of the manuscript)
python3 $P/fields_fig_response.py data/results_fields_dyn20_T2 output/response_fig_local_fields.pdf > output/figR1_summary.txt
rm -rf output/_fig3_inputs output/_spectra20
echo "done: figures in output/"
