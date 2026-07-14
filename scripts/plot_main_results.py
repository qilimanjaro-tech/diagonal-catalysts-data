#!/usr/bin/env python3
"""Generate the paper's main 3-regular dynamical-results figure."""

from __future__ import annotations

import glob
import json
import re
from collections import defaultdict

from paths import DATA_DIR, FIGURES_DIR, configure_runtime

configure_runtime()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import prl_style


DATA_PATTERN = str(DATA_DIR / "regular_graphs" / "*arr42019025*.json")
OUT = FIGURES_DIR / "fig_results_3reg_combined_n20.pdf"

RHO_BAND_EDGES = np.array(
    [-np.inf, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
)
BAND_LABELS = [
    "leak (<0)" if lo == -np.inf else f"{lo:.1f}-{min(hi, 1.0):.1f}"
    for lo, hi in zip(RHO_BAND_EDGES[:-1], RHO_BAND_EDGES[1:])
]
COL = {
    "ham2_full": prl_style.ORDER_COLORS[2],
    "ham3_full": prl_style.ORDER_COLORS[3],
    "ham4_full": prl_style.ORDER_COLORS[4],
    "ham5_full": prl_style.ORDER_COLORS[5],
    "problem": prl_style.BASELINE_COLOR,
}
LAB = {
    "ham2_full": "order 2",
    "ham3_full": "order 3",
    "ham4_full": "order 4",
    "ham5_full": "order 5",
    "problem": r"$C=H_P$",
}
DMAX = 10


def load_data() -> tuple[list[dict], list[float]]:
    paths = sorted(glob.glob(DATA_PATTERN))
    if not paths:
        raise FileNotFoundError(f"No files matched {DATA_PATTERN}")
    instances: list[dict] = []
    config: dict = {}
    for path in paths:
        with open(path) as f:
            doc = json.load(f)
        config = doc.get("config", config)
        instances.extend(doc["instances"])
    nmax = max(int(inst["n_qubits"]) for inst in instances)
    instances = [inst for inst in instances if int(inst["n_qubits"]) == nmax]
    t_list = [float(t) for t in config.get("T_list", [])]
    if not t_list:
        t_list = [float(t) for t in instances[0]["methods"]["vanilla"]["T_list"]]
    return instances, t_list


def rho_band_masses(hist: np.ndarray, rho_centers: np.ndarray) -> np.ndarray:
    idx = np.digitize(rho_centers, RHO_BAND_EDGES) - 1
    idx = np.clip(idx, 0, len(BAND_LABELS) - 1)
    return np.array([hist[idx == b].sum() for b in range(len(BAND_LABELS))], float)


def bootstrap_ci(stacked: np.ndarray, samples: int = 2000, seed: int = 0):
    matrix = np.asarray(stacked, float)
    med = np.nanmedian(matrix, axis=0)
    if len(matrix) < 2:
        return med, med, med
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(matrix), size=(samples, len(matrix)))
    boot = np.nanmedian(matrix[indices], axis=1)
    return med, np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)


def full_methods(instances: list[dict]) -> list[str]:
    available = set(instances[0]["methods"])
    hamming = sorted(
        (name for name in available if re.fullmatch(r"ham\d+_full", name)),
        key=lambda name: int(re.search(r"\d+", name).group()),
    )
    return hamming + (["problem"] if "problem" in available else [])


def collect_band_shifts(instances: list[dict], methods: list[str], n_t: int):
    shifts: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    for inst in instances:
        edges = np.asarray(inst["energy_bin_edges"], float)
        centers = 0.5 * (edges[:-1] + edges[1:])
        rho_centers = centers / float(inst["E_min_exact"])
        vanilla = np.asarray(inst["methods"]["vanilla"]["energy_hist_per_T"], float)
        for ti in range(n_t):
            van_bands = rho_band_masses(vanilla[ti], rho_centers)
            for method in methods:
                hist = np.asarray(inst["methods"][method]["energy_hist_per_T"], float)[ti]
                shifts[(method, ti)].append(rho_band_masses(hist, rho_centers) - van_bands)
    return shifts


def errorbar(ax, x, med, lo, hi, method, marker_size=3.2):
    color = COL[method]
    ax.errorbar(
        x,
        med,
        yerr=[med - lo, hi - med],
        marker="o",
        ms=marker_size,
        lw=1.3,
        ls="--" if method == "problem" else "-",
        color=color,
        mfc="white",
        mec=color,
        mew=0.9,
        capsize=2,
        elinewidth=0.7,
        label=LAB[method],
    )


def main() -> None:
    prl_style.apply_prl_style()
    instances, t_list = load_data()
    methods = full_methods(instances)
    shifts = collect_band_shifts(instances, methods, len(t_list))
    nq = max(int(inst["n_qubits"]) for inst in instances)
    band_x = np.arange(len(BAND_LABELS))
    d_axis = np.arange(nq + 1)

    fig, axes = plt.subplots(2, len(t_list), figsize=(7.4, 4.3))
    for ti, T in enumerate(t_list):
        ax = axes[0, ti]
        ax.axvspan(len(BAND_LABELS) - 1.5, len(BAND_LABELS) - 0.5,
                   color=prl_style.ORDER_COLORS[3], alpha=0.10, lw=0, zorder=0)
        for method in methods:
            med, lo, hi = bootstrap_ci(np.stack(shifts[(method, ti)]), seed=ti)
            errorbar(ax, band_x, med, lo, hi, method)
        ax.axhline(0, color="black", lw=0.6, alpha=0.7)
        ax.grid(alpha=0.3)
        ax.set_title(f"$T = {T:g}$", fontsize=9)
        ax.set_xticks(band_x)
        ax.set_xticklabels(BAND_LABELS, rotation=45, ha="right", fontsize=6)
        ax.set_xlabel(r"energy band $\rho=E/E_{\min}$", fontsize=8)
        if ti == 0:
            ax.set_ylabel(r"$\Delta$(prob. mass) vs vanilla", fontsize=8)
            ax.text(0.975, 0.96, "ground\nstate", transform=ax.transAxes, ha="right",
                    va="top", fontsize=5.6, color="0.4", linespacing=0.9)

        ax2 = axes[1, ti]
        ax2.axvspan(-0.5, 0.5, color=prl_style.ORDER_COLORS[3], alpha=0.10, lw=0, zorder=0)
        inset = ax2.inset_axes([0.45, 0.52, 0.5, 0.42])
        series = []
        for method in methods:
            values = []
            for inst in instances:
                cat = np.asarray(inst["methods"][method]["hamming_hist_per_T"], float)[ti]
                van = np.asarray(inst["methods"]["vanilla"]["hamming_hist_per_T"], float)[ti]
                values.append(cat[: nq + 1] - van[: nq + 1])
            med, lo, hi = bootstrap_ci(np.stack(values), seed=ti)
            errorbar(ax2, d_axis, med, lo, hi, method, marker_size=2.6)
            series.append((method, med, lo, hi))
        dz = np.arange(3)
        for method, med, lo, hi in series:
            errorbar(inset, dz, med[:3], lo[:3], hi[:3], method, marker_size=2.6)
        inset.axhline(0, color="black", lw=0.6, alpha=0.7)
        inset.set_xticks(dz)
        inset.set_xlim(-0.3, 2.3)
        inset.grid(alpha=0.3)
        inset.tick_params(labelsize=5.5)
        ax2.indicate_inset_zoom(inset, edgecolor="black", alpha=0.4)
        ax2.axhline(0, color="black", lw=0.6, alpha=0.7)
        ax2.grid(alpha=0.3)
        ax2.set_xlim(-0.5, DMAX + 0.5)
        ax2.set_xlabel(r"Hamming distance to nearest $z^\star$", fontsize=8)
        if ti == 0:
            ax2.set_ylabel(r"$\Delta$(prob. mass) vs vanilla", fontsize=8)
            ax2.text(0.03, 0.96, "ground\nstate", transform=ax2.transAxes, ha="left",
                     va="top", fontsize=5.6, color="0.4", linespacing=0.9)

    for row in (0, 1):
        ymin = min(axis.get_ylim()[0] for axis in axes[row])
        ymax = max(axis.get_ylim()[1] for axis in axes[row])
        for axis in axes[row]:
            axis.set_ylim(ymin, ymax)
            axis.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT)
    plt.close(fig)
    print(f"wrote {OUT} ({len(instances)} instances)")


if __name__ == "__main__":
    main()
