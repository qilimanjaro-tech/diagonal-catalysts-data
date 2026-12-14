# Diagonal Catalysts: Data and Figures

Data, code and figures for *Reshaping quantum annealing landscapes with diagonal catalysts*
(A. N. Cáliz, C. Ramon-Escandell, F. Paolella, J. Bosch, J. Nogué, A. Riera and J. Riu, *Quantum Science and Technology*).

The repository regenerates every quantitative figure and table of the paper from the data it contains: Figs. 3–6,
Table 1 and Figs. S1–S5 of the Supplemental Material. It also holds the code that produced that data, and the
local-field simulations behind Section 4 of the paper (Fig. R1 of the response to the referees).

## Quick start

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
sh make_figures.sh
```

The script runs no simulation and takes about a minute. It writes the figures and text summaries to `output/`, where you
can compare them with the manuscript versions in `figures/`. The script calls `python3`. On Windows, run it from Git Bash
with a `python3` on the `PATH`.

The plots need only numpy, pandas and matplotlib. numba and scipy are needed only to rerun the simulations.
The manuscript figures were drawn with matplotlib 3.11; other versions can shift the layout by a few pixels.

## Layout

```text
make_figures.sh              Regenerates all figures and tables from data/ (no simulation)
requirements.txt             Python dependencies
figures/                     The figure files used in the manuscript
data/
  instances_n20/             The 20-spin instances (200 per family) and the published per-instance results, with SHA256SUMS
  results_n20/               Exact state-vector results on the 20-spin instances, and the paper's tables
  results_n1024/             n = 1024 results: shell profiles, displacement by local descent, reference states
  results_spectra20/         Instantaneous spectrum and populations along the ramp, 30 3-regular instances (Fig. 5)
  instances_fields_n20/      20 3-regular and 20 complete instances with local-field draws, with SHA256SUMS
  results_fields_dyn20/      Pulse with local fields, T = 6 and 14
  results_fields_dyn20_T2/   Pulse with local fields, T = 2, and the tables joined over T (Fig. R1)
scripts/
  plotting/                  One script per figure or table; reads data/, writes figures and tables
  simulation/                Scripts that produced data/; lib.py and gen_src/ hold the shared code
                             (simulated annealing, shell formulas, instance generator, catalyst construction)
output/                      Not tracked; written by make_figures.sh
```

Run every script from the repository root, for example `python3 scripts/simulation/paper20_dyn.py`: the paths inside
the scripts are relative to the root.

## Figure by figure

All plotting scripts are in `scripts/plotting/` and all data files in `data/`.

| In the manuscript | Output | Plotting script | Data read | Produced by (`scripts/simulation/`) |
|---|---|---|---|---|
| Fig. 3: reshaped funnel and displaced ground state (n = 20 and n = 1024) | `fig_statics_n20_n1024.pdf` | `paper20_fig_statics.py` | `results_n20/paper20_statics_fig_k3.npz`, `results_n1024/ref_profile_k3.npz`, `results_n1024/manifold_relax.csv` | `paper20_statics_fig.py` (n = 20); `manifold_relax.py`, from the states of `run.py` and `manifold_refs.py` (n = 1024) |
| Fig. 4: ramp to H_P + λC by strength and sweep time | `fig_lam_heatmap_3reg_n20.pdf` | `paper20_fig_lam.py` (figure); `paper20_lam_summary.py` (numbers quoted in the text, including the kept and displaced instances of Sections 3.2 and 3.3) | `results_n20/paper20_lam_runs.csv`, `paper20_lam_statics.csv`; `paper20_runs.csv` for the pulse | `paper20_lam.py` |
| Fig. 5: instantaneous spectrum and ground-state population along the ramp | `fig_spectrum_ramp_3reg_n20.pdf` | `spectra20_fig_paper.py` (figure, T = 10); `scripts/simulation/spectra20_summary.py` (numbers quoted in the text) | `results_spectra20/spectra20_profiles.npz` | `spectra20.py`, collected by `spectra20_summary.py` |
| Fig. 6: probability redistribution | `fig_results_3reg_combined_n20.pdf` | `paper20_fig_results.py` | `results_n20/paper20_hist_k3.npz` | `paper20_hist.py` |
| Table 1: connectivity dependence | `results_n20/conn_table.csv` | `conn_table.py` | `results_n20/`: `sk_test_statics.csv`, `paper20_runs.csv`, `paper20_lam_runs.csv`, `norm_test_runs.csv`, `paper20_ramp_runs.csv`, `sk_test_runs.csv`, `static_by_order.csv`; `results_n1024/manifold_relax.csv` | `sk_test.py`, `norm_test.py`, `paper20_ramp.py`, `paper20_lam.py`, `paper20_dyn.py`, `static_by_order.py`, `manifold_relax.py` |
| Fig. S1: per-instance catalyzed vs uncatalyzed, P0.95 and P(δ ≤ 2), all sweep times overlaid | `fig_supp_paired_scatter.pdf` | `paper20_fig_supp_compact.py` | `results_n20/paper20_runs.csv` | `paper20_dyn.py` (scheme `s2_0.1`), collected by `paper20_dyn_summary.py` |
| Fig. S2: distribution of the paired ratio P^cat/P^base, every threshold and both baselines | `fig_supp_gain_distributions.pdf` | `paper20_fig_supp_compact.py` | `results_n20/paper20_runs.csv` | as Fig. S1 |
| Fig. S3: complete graph, path orders m = 2–5 | `fig_supp_sk_orders.pdf` | `paper20_fig_supp_compact.py` | `results_n20/paper20_runs.csv` | as Fig. S1 |
| Fig. S4: catalyst-to-problem Frobenius-norm ratio | `fig_supp_frobenius.pdf` | `paper20_fig_supp_compact.py` (figure); `plot_frobenius.py` (per-instance ratios) | `results_n20/per_instance_unit_peak_frobenius.csv`, written by `plot_frobenius.py` from `instances_n20/paper20_k{3,4,5}.npz` (couplings and stored catalyst norms) | — |
| Fig. S5: median paired gains and fraction improved, as tiles | `fig_supp_gain_tiles.pdf` | `paper20_fig_supp_compact.py` | `results_n20/paper20_runs.csv` | as Fig. S1 |
| Paired gains quoted in the main text and the Supplemental Material | `results_n20/paper20_tables.{csv,md}` | `paper20_tables.py` | `results_n20/paper20_runs.csv`, published per-instance tables in `instances_n20/` | `paper20_dyn.py` |

| Fig. R1 of the response to the referees: pulse with local fields (Section 4 of the manuscript) | `response_fig_local_fields.pdf` | `fields_fig_response.py` | `results_fields_dyn20_T2/k3_all_arms_all_T.csv`, `sk_all_arms_all_T.csv` | `fields_dyn20.py`, `fields_dyn20_m2.py`, `fields_dyn20_T2.py`, joined by `fields_join_all_T.py` |

Figs. 1 and 2 are conceptual illustrations and are not generated from numerical data.

In Fig. 3(a,c), ξ_d is the separation between the shells at Hamming distance d and d + 1. Panel (a), n = 20, shows
d = 0, …, n/2 (d/n = 0 to 0.5). Shell n/2 + 1 has the same statistics as shell n/2 − 1 (global spin flip), so
ξ_{n/2} = −ξ_{n/2−1} and the ratio at d/n = 0.5 equals the one at 0.45. The closed form used for ξ_d agrees with full
enumeration of the 2^20 configurations to 1e-14. Panel (c), n = 1024, shows d = 1, …, n/2 − 1.

`paper20_fig_supp_compact.py` also writes `table_supp_paired_gains.tex`, the medians of Figs. S2 and S5 as a LaTeX table
(not in the manuscript).

## Instances

All the n = 20 results use the same instances: 200 per family, couplings drawn uniformly from [−1, 1]. They come from the
array jobs of the original submission. The raw runs of those jobs are in the history of this repository (commit `b16fd108`).

| Array ID | Dataset | File in `data/instances_n20/` |
|---|---|---|
| `42019025` | signed 3-regular, `n = 20` | `paper20_k3.npz` |
| `42015981` | signed 4-regular, `n = 20` | `paper20_k4.npz` |
| `42016306` | signed 5-regular, `n = 20` | `paper20_k5.npz` |
| `43182333` | signed-continuous SK, `n = 20` | `paper20_sk.npz` |

Each file holds the couplings `J`, the seeds, and a fingerprint of the catalysts C^(2)–C^(5) (columns listed in
`fingerprint_columns`). `scripts/simulation/paper20_check.py` checks the fingerprint against a rebuild of the catalysts.
`paper_*_per_instance.csv` are the per-instance results published with the original submission.

The spectra of Fig. 5 use the first 30 instances of `paper20_k3.npz`.

The local-field runs use their own instances, in `data/instances_fields_n20/` (checksums in `SHA256SUMS`): 20 3-regular
(`k3_*.npz`) and 20 complete (`sk_*.npz`) graphs with n = 20, max|J| = 1, and fields h_i = A u_i with u_i uniform in [−1, 1]
and A = 0, 0.1, 1, 10. They were frozen once by `fields_dyn20.py freeze` and must not be regenerated.

The n = 1024 results in `data/results_n1024/` come from 100 3-regular instances and 50 each of 4- and 5-regular.
The 1024-spin instances themselves (about 1 GB) are not included. They are available from the authors on request.

## Regenerating the data

Every simulation script is resumable: it writes one part file per instance and skips the parts that exist. Repeat the
command until it prints `DONE`. All use the exact state vector on the frozen instances; nothing is drawn from random seeds.

```bash
S=scripts/simulation

# Pulse of the paper, T = 2, 6, 10, all families and protocols (second-order splitting, dt = 0.1)
python3 $S/paper20_dyn.py --schemes s2_0.1 --arms all
python3 $S/paper20_dyn.py --schemes s2_0.1 --fams sk --arms upto4
python3 $S/paper20_dyn.py --schemes s2_0.1 --fams sk --arms m5
python3 $S/paper20_dyn_summary.py               # data/results_n20/paper20_runs.csv, reproduction and step-size checks
python3 $S/paper20_hist.py --fams k3            # fine histograms for Fig. 6

# Ramp to H_P + lambda C at fixed norm (Fig. 4) and its statics
python3 $S/paper20_lam.py

# Fixed-strength ramps on the four families (Table 1)
python3 $S/paper20_ramp.py                      # strength 1, couplings as drawn, regular graphs
python3 $S/sk_test.py                           # the same on the complete graph, plus depth and frustration
python3 $S/norm_test.py                         # strength 0 and 1 at the norm of the driver

# Statics at n = 20 (Fig. 3, top row): xi_d for d = 0..n/2, ground-state and descent distances; about two minutes
python3 $S/paper20_statics_fig.py

# Spectrum along the ramp (Fig. 5): Lanczos in the spin-flip-symmetric sector, about 80 s per part, 1.8 CPU hours in total.
# Checkpoints go to ~/spectra20_ckpt and are removed when a part is complete.
python3 $S/spectra20.py --workers 4 --time-limit 100000
python3 $S/spectra20_summary.py                 # data/results_spectra20/spectra20_instances.csv, spectra20_profiles.npz

# Pulse with local fields (Fig. R1), dt = 0.05
python3 $S/fields_dyn20.py run && python3 $S/fields_dyn20.py summary         # T = 6, 14; order 4 (k3), order 2 (sk)
python3 $S/fields_dyn20_m2.py run && python3 $S/fields_dyn20_m2.py summary   # T = 6, 14; order 2 on k3
python3 $S/fields_dyn20_T2.py                                                # T = 2, every arm
python3 $S/fields_join_all_T.py                 # data/results_fields_dyn20_T2/{k3,sk}_all_arms_all_T.csv
```

The n = 1024 results (`data/results_n1024/`, `data/results_n20/static_by_order*.csv`) need the 1024-spin instances in
`data/instances_n1024/`. With them in place:

```bash
python3 $S/manifold_refs.py && python3 $S/manifold_relax.py   # reference states, displacement by local descent, shell profiles
python3 $S/static_by_order.py                                 # funnel gain per coupling weight by order and degree
```

`run.py` and `static_by_order.py` also need intermediate inputs that are not included: the `exact` module imported by
`proc.py`, and `data/results_variants/`, written by `variants_static.py`.

## What the columns mean

`data/results_n20/paper20_runs.csv` has one row per instance, sweep time and protocol:

- `fam`: `k3`, `k4`, `k5` (regular graphs) or `sk` (complete graph); `idx`: instance number, 0 to 199; `seed`: the paper's seed.
- `arm`: `vanilla` (no catalyst), `m2` to `m5` (path order), `problem` (reinforced baseline C = H_P).
- `scheme`: `s2_0.1` is the one used in the paper; `paper` is the published first-order circuit, kept for the reproduction check.
- `p90`, `p95`, `p98`: probability of E_P/E_GS at or above 0.90, 0.95, 0.98; `pgs`: probability of the ground state.
- `band0` to `band10`: probability in bands of E_P/E_GS (below 0, then width 0.1); `ham0` to `ham10`: probability by Hamming distance to the ground state.

The ramp tables (`paper20_lam_runs.csv`, `norm_test_runs.csv`, `paper20_ramp_runs.csv`, `sk_test_runs.csv`) use `m` for the
order (0 is the ramp to H_P), `lam` for the strength, and the suffix `_end` for scores taken on the optimum of the final
Hamiltonian H_P + λC instead of on H_P.

`data/results_spectra20/spectra20_instances.csv` has one row per instance and arm (`HP`: ramp to H_P; `m2`, `m4`: ramp to
H_P + C^(m) at λ = 1, all at equal norm): minimum gap `gap_min` and its position `s_min`, adiabatic sensitivity
|⟨1|∂_sH|0⟩|/Δ² at the minimum gap (`sens_at_min`) and its maximum along the ramp (`sens_max`), ground-state population at
s = 0.5 and at the end of the grid (`pop0_half_T*`, `pop0_end_T*`), and final probability of the optimum (`pown_T*`).
`spectra20_profiles.npz` holds the same quantities along the grid of s, as arrays [arm, instance, grid point].

In the local-field tables (`fields_dyn20_*.csv`, `*_all_arms_all_T.csv`), `arm` is `vanilla` (no catalyst), `reinforced`
(C = H_P), `paper` (catalyst built from J alone) or `sparse` (catalyst with the local-field terms and without the couplers
proportional to −h_i h_j); on `k3` the suffix gives the order (`paper2`, `paper4`, `sparse2`, `sparse4`). `structured` and
`shuffled` are ramps to H_P + C and to a control with shuffled signs, not used in the figure. `P095` is the probability of
ending within 5% of the optimum energy of H_P, and `PGS` the probability of the optimum.

## Numerics

- The original submission used 10,000 shots of a first-order circuit with dt = 0.1. Its exact state reproduces the published values within shot noise.
- The revised figures use the exact state vector with a second-order scheme at dt = 0.1, which agrees with dt = 0.025 to within 0.7%.
- Probabilities are sums of |ψ|² over the configurations that meet the stated condition. No sampling and no energy binning.
- `data/results_n20/paper20_tables.md` lists the exact values next to the published ones.

## License

MIT. See `LICENSE`.
