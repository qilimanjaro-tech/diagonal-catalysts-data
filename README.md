# Diagonal Catalysts: Data and Figures

Data, code and figures for *Reshaping quantum annealing landscapes with diagonal catalysts*
(A. N. Cáliz, C. Ramon-Escandell, F. Paolella, J. Bosch, J. Nogué, A. Riera and J. Riu, *Quantum Science and Technology*).

The repository has two parts:

- **`revision/`** holds the code and data for the revised manuscript. It regenerates Figs. 3–5, Table 1,
  Figs. S1–S8 and Tables S1–S2. It also holds the simulation scripts that produced that data.
- **`data/`, `scripts/`, `results/`** hold the package from the original submission. It includes the raw runs that the
  20-spin instances were taken from, and it generates Fig. S9, which did not change in the revision.

## Repository layout

```text
revision/                    Revised manuscript (see revision/README.md)
  make_figures.sh            Regenerates every revised figure and table from the bundled data
  *.py, lib.py, gen_src/     Plotting, table and simulation scripts; instance generator and catalyst construction
  instances_paper20/         The paper's 20-spin instances (3-, 4-, 5-regular, complete; 200 each), with SHA256SUMS
  results_paper20/           Exact state-vector results on the 20-spin instances
  results_manifold/          n = 1024 results: shell profiles, descent displacement, reference states
  figures_reference/         The figure files used in the manuscript
data/                        Raw runs from the original submission (JSON / NPZ)
  regular_graphs/            3-, 4-, and 5-regular Ising instances, n = 20
  sk/                        Sherrington-Kirkpatrick instances, n = 20
  static_landscape/          Cached shell statistics (original static figure)
scripts/                     Plotting scripts for the original submission
results/
  figures/                   Figures of the original submission
  tables/                    Per-instance and aggregate tables of the original submission
requirements.txt             Python dependencies
```

## Reproduce the figures

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt

# Revised manuscript: Figs. 3-5, Table 1, Figs. S1-S8, Tables S1-S2 (about one minute, runs no simulation)
sh revision/make_figures.sh

# Fig. S9 (and the figures of the original submission)
python scripts/generate_all.py
```

`make_figures.sh` writes the figures to `revision/figures/`, where you can compare them with `revision/figures_reference/`.
It also writes text summaries of Fig. 4, Table 1 and the supplementary tables. It calls `python3`. On Windows, run it from
Git Bash with a `python3` on the `PATH`. The plots need only numpy, pandas and matplotlib. numba and scipy are needed
only to rerun the simulations, as described in [`revision/README.md`](revision/README.md).

## Figure map (revised manuscript)

| Paper result | Output | Script |
|---|---|---|
| Fig. 3: reshaped funnel and displaced ground state (n = 20 and n = 1024) | `fig_statics_n20_n1024.pdf` | `revision/paper20_fig_statics.py` |
| Fig. 4: ramp to H_P + λC by strength and sweep time | `fig_lam_heatmap_3reg_n20.pdf` | `revision/paper20_lam_summary.py` |
| Fig. 5: probability redistribution | `fig_results_3reg_combined_n20.pdf` | `revision/paper20_fig_results.py` |
| Table 1: connectivity dependence | `revision/results_paper20/conn_table.csv` | `revision/conn_table.py` |
| Figs. S1–S8: per-instance scatter plots (regular graphs and SK) | `fig_fixed_order_scatter_*.pdf`, `fig_hamming_delta_le2_*.pdf`, `fig_sk_*.pdf` | `revision/paper20_fig_scatter.py` |
| Tables S1–S2 and the pulse numbers in the text | `revision/results_paper20/paper20_tables.{csv,md}` | `revision/paper20_tables.py` |
| Fig. S9: catalyst-to-problem Frobenius-norm ratio | `results/figures/fig_unit_peak_frobenius_ratio.pdf` | `scripts/plot_frobenius.py` |

Figs. 1 and 2 are conceptual illustrations and are not generated from numerical data.

The revised dynamics use the exact state vector with a second-order splitting at dt = 0.1, which agrees with dt = 0.025 to
within 0.7%. The original submission used 10,000 shots of a first-order circuit. `revision/results_paper20/paper20_tables.md`
lists the exact values next to the published ones.

## Datasets

All the n = 20 results use the same instances: 200 per family, couplings drawn uniformly from [−1, 1].
The revision stores them in `revision/instances_paper20/`, frozen from commit `b16fd108` of this repository. The raw runs of the
original submission keep their original names, and array-job IDs identify them:

| Array ID | Dataset | Instances | Revision file |
|---|---|---:|---|
| `42019025` | signed 3-regular, `n = 20` | 200 | `paper20_k3.npz` |
| `42015981` | signed 4-regular, `n = 20` | 200 | `paper20_k4.npz` |
| `42016306` | signed 5-regular, `n = 20` | 200 | `paper20_k5.npz` |
| `43182333` | signed-continuous SK, `n = 20` | 200 | `paper20_sk.npz` |

The n = 1024 results in `revision/results_manifold/` come from 100 3-regular instances, plus 50 each of 4- and 5-regular.
The 1024-spin instances themselves (about 1 GB) are not included. They are available from the authors on request.

## License

MIT. See `LICENSE`.
