# Code and data for the figures of "Reshaping quantum annealing landscapes with diagonal catalysts" (revised manuscript, QST-105927)

Prepared on 2 December 2026. This bundle regenerates every figure and table that changed in the revision from the data it contains,
and holds the code that produced that data.

## Quick start

```
sh make_figures.sh
```

Needs Python 3.10 with numpy, numba, pandas and matplotlib. It runs no simulation and takes under a minute. The figures are written to
`figures/` and can be compared with the versions used in the manuscript, in `figures_reference/`.

## Layout

| Path | Content |
|---|---|
| `make_figures.sh` | Runs the plotting and table scripts on the bundled data |
| `*.py` (top level) | Plotting scripts and the simulation scripts that produced the data (table below) |
| `lib.py`, `proc.py`, `gen_src/` | Shared code: simulated annealing and shell formulas (`lib.py`), the paper's instance generator and catalyst construction (`gen_src/qalib.py`, `gen_src/point1lib.py`) |
| `instances_paper20/` | The paper's own 20-spin instances, 200 per family (3-, 4-, 5-regular, complete), frozen from `github.com/qilimanjaro-tech/diagonal-catalysts-data` (commit b16fd108), with `SHA256SUMS` |
| `results_paper20/` | Results on the 20-spin instances (one row per instance, protocol and sweep time) |
| `results_manifold/` | Results at n = 1024: shell profiles, displacement by local descent, and the reference states they start from |
| `figures_reference/` | The eleven figure files used in the manuscript |
| `figures/` | Empty; filled by `make_figures.sh` |

## Figure by figure

| In the manuscript | Plotting script | Data read | Script that produced the data |
|---|---|---|---|
| Fig. 3, statics at n = 20 and n = 1024 | `paper20_fig_statics.py` | `results_paper20/paper20_statics_fig_k3.npz`, `results_manifold/ref_profile_k3.npz`, `results_manifold/manifold_relax.csv` | `paper20_statics_fig.py` (n = 20); `manifold_relax.py`, starting from the states of `run.py` and `manifold_refs.py` (n = 1024) |
| Fig. 4, ramp to H_P + lambda C by strength and sweep time | `paper20_lam_summary.py` (third argument `abs`) | `results_paper20/paper20_lam_runs.csv`, `paper20_lam_statics.csv` | `paper20_lam.py` |
| Fig. 5, probability redistribution | `paper20_fig_results.py` | `results_paper20/paper20_hist_k3.npz` | `paper20_hist.py` |
| Figs. S1 to S8, per-instance scatter plots | `paper20_fig_scatter.py` | `results_paper20/paper20_runs.csv` | `paper20_dyn.py` (scheme `s2_0.1`), collected by `paper20_dyn_summary.py` |
| Tables S1, S2 and the pulse numbers in the text | `paper20_tables.py` | `results_paper20/paper20_runs.csv`, published per-instance tables in `instances_paper20/` | `paper20_dyn.py` |
| Table 1, connectivity dependence | `conn_table.py` | `sk_test_statics.csv`, `paper20_runs.csv`, `paper20_lam_runs.csv`, `norm_test_runs.csv`, `paper20_ramp_runs.csv`, `sk_test_runs.csv`, `static_by_order.csv` (all in `results_paper20/`), `results_manifold/manifold_relax.csv` | `sk_test.py`, `norm_test.py`, `paper20_ramp.py`, `paper20_lam.py`, `paper20_dyn.py`, `static_by_order.py`, `manifold_relax.py` |

Figs. 1 and 2 and Fig. S9 are unchanged from the original submission and are not part of this bundle.

## Regenerating the data

Every simulation script is resumable: it writes one part file per instance and skips the parts that exist. Repeat the command until it
prints `DONE`. All use the exact state vector on the frozen instances; nothing is drawn from random seeds.

```
# Pulse of the paper, T = 2, 6, 10, all families and protocols (second-order splitting, dt = 0.1)
python3 paper20_dyn.py --schemes s2_0.1 --arms all
python3 paper20_dyn.py --schemes s2_0.1 --fams sk --arms upto4
python3 paper20_dyn.py --schemes s2_0.1 --fams sk --arms m5
python3 paper20_dyn_summary.py                  # results_paper20/paper20_runs.csv, reproduction and step-size checks
python3 paper20_hist.py --fams k3               # fine histograms for Fig. 5

# Ramp to H_P + lambda C at fixed norm (Fig. 4) and its statics
python3 paper20_lam.py

# Fixed-strength ramps on the four families (Table 1)
python3 paper20_ramp.py                         # strength 1, couplings as drawn, regular graphs
python3 sk_test.py                              # the same on the complete graph, plus depth and frustration
python3 norm_test.py                            # strength 0 and 1 at the norm of the driver

# Statics at n = 20 (Fig. 3, top row)
python3 paper20_statics_fig.py
```

The n = 1024 results (`results_manifold/`, `static_by_order*.csv`) need the frozen 1024-spin instances, which are about 1 GB and are not
in this bundle. They are available from the authors on request. With them in place:

```
python3 manifold_refs.py && python3 manifold_relax.py      # reference states, displacement by local descent, shell profiles
python3 static_by_order.py                                 # funnel gain per coupling weight by order and degree
```

## What the columns mean

`results_paper20/paper20_runs.csv`, one row per instance, sweep time and protocol:

- `fam`: `k3`, `k4`, `k5` (regular graphs) or `sk` (complete graph); `idx`: instance number, 0 to 199; `seed`: the paper's seed.
- `arm`: `vanilla` (no catalyst), `m2` to `m5` (path order), `problem` (reinforced baseline C = H_P).
- `scheme`: `s2_0.1` is the one used in the paper; `paper` is the published first-order circuit, kept for the reproduction check.
- `p90`, `p95`, `p98`: probability of E_P/E_GS at or above 0.90, 0.95, 0.98; `pgs`: probability of the ground state.
- `band0` to `band10`: probability in bands of E_P/E_GS (below 0, then width 0.1); `ham0` to `ham10`: probability by Hamming distance to the ground state.

The ramp tables (`paper20_lam_runs.csv`, `norm_test_runs.csv`, `paper20_ramp_runs.csv`, `sk_test_runs.csv`) use `m` for the order (0 is the
ramp to H_P), `lam` for the strength, and the suffix `_end` for scores taken on the optimum of the final Hamiltonian H_P + lambda C
instead of on H_P.

## Numerics

- The published runs used 10,000 shots of a first-order circuit with dt = 0.1. Its exact state reproduces the published values within shot noise.
- The revised figures use the exact state vector with a second-order scheme at dt = 0.1, which agrees with dt = 0.025 to within 0.7%.
- Probabilities are sums of |psi|^2 over the configurations that meet the stated condition. No sampling and no energy binning.
