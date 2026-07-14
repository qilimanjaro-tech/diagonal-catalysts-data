# Diagonal Catalysts: Data and Figures

Reproducibility package for *Reshaping quantum annealing landscapes with diagonal catalysts*.
It contains the numerical data, plotting code, generated figures, and summary tables used in the paper.

## Repository layout

```text
data/
  regular_graphs/     3-, 4-, and 5-regular Ising instances
  sk/                 Sherrington-Kirkpatrick instances
  static_landscape/   Cached shell statistics for Figure 4
scripts/              Figure and table generators
results/
  figures/            Generated PDF and PNG figures
  tables/             Per-instance and aggregate numerical results
requirements.txt      Python dependencies
```

The raw JSON and NPZ files retain their original names and contents. Array-job IDs identify the regular-graph datasets:

| Array ID | Dataset | Instances |
|---|---|---:|
| `42019025` | signed 3-regular, `n = 20` | 200 |
| `42015981` | signed 4-regular, `n = 20` | 200 |
| `42016306` | signed 5-regular, `n = 20` | 200 |
| `43182333` | signed-continuous SK, `n = 20` | 200 |

## Reproduce the results

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
python scripts/generate_all.py
```

The command regenerates and verifies the 11 quantitative paper figures. It writes plots to `results/figures/` and numerical summaries to `results/tables/`. Individual plotting scripts can also be run directly.

## Figure map

| Paper result | Output | Script |
|---|---|---|
| Figure 3: probability redistribution | `fig_results_3reg_combined_n20.pdf` | `plot_main_results.py` |
| Figure 4: static landscape diagnostics | `fig_combined3_3reg_n20_colV2.pdf` | `plot_static_landscape.py` |
| Regular-graph energy-band robustness | `fig_fixed_order_scatter_*.pdf` | `plot_regular_rho.py` |
| Regular-graph near-solution probability | `fig_hamming_delta_le2_*.pdf` | `plot_regular_hamming.py` |
| SK benchmarks | `fig_sk_*.pdf` | `plot_sk.py` |
| Coupling-strength control | `fig_unit_peak_frobenius_ratio.pdf` | `plot_frobenius.py` |

Figures 1 and 2 are conceptual illustrations and are not generated from numerical data.

## License

Apache-2.0. See `LICENSE`.
