#!/usr/bin/env python3
"""Relative top-band improvement diagnostics for the PRL k-regular data.

This addresses the presentation cautions around relative gains:
  1. show catalyzed vs vanilla probability on log-log axes;
  2. quote the fraction of improved instances;
  3. use one fixed order per graph family instead of per-panel best order;
  4. repeat the summary for several rho thresholds.
"""

from __future__ import annotations

import csv
import glob
import json

from paths import DATA_DIR, FIGURES_DIR, TABLES_DIR, configure_runtime

configure_runtime()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np


RUNS = {
    "3reg_n20": {
        "label": "3-regular n=20",
        "pattern": str(DATA_DIR / "regular_graphs" / "*arr42019025*.json"),
        "method": "ham4_full",
        "method_label": "order 4",
    },
    "4reg_n20": {
        "label": "4-regular n=20",
        "pattern": str(DATA_DIR / "regular_graphs" / "*arr42015981*.json"),
        "method": "ham3_full",
        "method_label": "order 3",
    },
    "5reg_n20": {
        "label": "5-regular n=20",
        "pattern": str(DATA_DIR / "regular_graphs" / "*arr42016306*.json"),
        "method": "ham2_full",
        "method_label": "order 2",
    },
}

THRESHOLDS = [0.90, 0.95, 0.98]
FLOOR = 1e-4
BASELINES = {
    "vanilla": "vanilla",
    "problem": r"$C=H_P$",
}


def load_instances(pattern: str) -> list[dict]:
    instances: list[dict] = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            instances.extend(json.load(f)["instances"])
    nmax = max(int(inst["n_qubits"]) for inst in instances)
    return [inst for inst in instances if int(inst["n_qubits"]) == nmax]


def rho_mass(inst: dict, method: str, ti: int, rho_lo: float) -> float:
    edges = np.asarray(inst["energy_bin_edges"], float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    rho = centers / float(inst["E_min_exact"])
    hist = np.asarray(inst["methods"][method]["energy_hist_per_T"], float)[ti]
    return float(hist[rho >= rho_lo].sum())


def stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, float)
    arr = arr[np.isfinite(arr)]
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "p05": float(np.quantile(arr, 0.05)),
        "p95": float(np.quantile(arr, 0.95)),
        "mean": float(np.mean(arr)),
        "frac_pos": float(np.mean(arr > 0.0)),
    }


def collect_rows() -> list[dict]:
    rows: list[dict] = []
    for group, spec in RUNS.items():
        instances = load_instances(spec["pattern"])
        t_list = [float(t) for t in instances[0]["methods"]["vanilla"]["T_list"]]
        for ti, T in enumerate(t_list):
            for rho_lo in THRESHOLDS:
                for baseline in BASELINES:
                    for inst_idx, inst in enumerate(instances):
                        v = rho_mass(inst, baseline, ti, rho_lo)
                        c = rho_mass(inst, spec["method"], ti, rho_lo)
                        rows.append(
                            {
                                "group": group,
                                "label": spec["label"],
                                "method": spec["method"],
                                "method_label": spec["method_label"],
                                "baseline": baseline,
                                "instance": inst.get("instance_idx", inst_idx),
                                "seed": inst.get("seed"),
                                "T": T,
                                "rho_lo": rho_lo,
                                "baseline_mass": v,
                                "catalyst_mass": c,
                                "abs_delta": c - v,
                                "rel_delta": (c - v) / v if v > 0 else np.nan,
                            }
                        )
    return rows


def write_summary(rows: list[dict]) -> None:
    fieldnames = list(rows[0])
    with (TABLES_DIR / "fixed_order_threshold_per_instance.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows: list[dict] = []
    for group, spec in RUNS.items():
        for baseline in BASELINES:
            for rho_lo in THRESHOLDS:
                for T in sorted({r["T"] for r in rows if r["group"] == group}):
                    subset = [
                        r for r in rows
                        if r["group"] == group
                        and r["baseline"] == baseline
                        and r["rho_lo"] == rho_lo
                        and abs(r["T"] - T) < 1e-12
                    ]
                    rel = stats([r["rel_delta"] for r in subset])
                    absd = stats([r["abs_delta"] for r in subset])
                    base = stats([r["baseline_mass"] for r in subset])
                    cat = stats([r["catalyst_mass"] for r in subset])
                    summary_rows.append(
                        {
                            "group": group,
                            "label": spec["label"],
                            "method_label": spec["method_label"],
                            "baseline": baseline,
                            "T": T,
                            "rho_lo": rho_lo,
                            "n": rel["n"],
                            "baseline_median": base["median"],
                            "catalyst_median": cat["median"],
                            "abs_delta_median": absd["median"],
                            "rel_delta_median": rel["median"],
                            "rel_delta_q25": rel["q25"],
                            "rel_delta_q75": rel["q75"],
                            "rel_delta_p05": rel["p05"],
                            "rel_delta_p95": rel["p95"],
                            "frac_improved": rel["frac_pos"],
                        }
                    )

    with (TABLES_DIR / "fixed_order_threshold_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    lines = [
        "# Fixed-Order Relative Improvement and Threshold Sensitivity",
        "",
        "Order choice is fixed by family, not by panel: 3-reg order 4, 4-reg order 3, 5-reg order 2.",
        "Relative improvement is `(P(rho >= rho_lo)_cat - P(rho >= rho_lo)_baseline) / P(rho >= rho_lo)_baseline`.",
        "",
        "| graph | order | baseline | rho_lo | T | baseline median | catalyst median | median abs delta | median relative | IQR relative | improved |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['label']} | {row['method_label']} | {BASELINES[row['baseline']]} | "
            f"{row['rho_lo']:.2f} | {row['T']:g} | "
            f"{row['baseline_median']:.4f} | {row['catalyst_median']:.4f} | "
            f"{row['abs_delta_median']:+.4f} | {100 * row['rel_delta_median']:+.0f}% | "
            f"{100 * row['rel_delta_q25']:+.0f}% to {100 * row['rel_delta_q75']:+.0f}% | "
            f"{100 * row['frac_improved']:.0f}% |"
        )
    (TABLES_DIR / "fixed_order_threshold_summary.md").write_text("\n".join(lines) + "\n")


def plot_scatter(rows: list[dict], rho_lo: float = 0.98, baseline: str = "vanilla") -> None:
    fig, axes = plt.subplots(3, 3, figsize=(9.0, 8.2), sharex=False, sharey=False)
    for ri, (group, spec) in enumerate(RUNS.items()):
        for ci, T in enumerate([2.0, 6.0, 10.0]):
            subset = [
                r for r in rows
                if r["group"] == group
                and r["baseline"] == baseline
                and abs(r["T"] - T) < 1e-12
                and abs(r["rho_lo"] - rho_lo) < 1e-12
            ]
            x = np.array([r["baseline_mass"] for r in subset], float)
            y = np.array([r["catalyst_mass"] for r in subset], float)
            rel = np.array([r["rel_delta"] for r in subset], float)
            ax = axes[ri, ci]
            lo = max(FLOOR, min(np.min(x[x > 0]), np.min(y[y > 0])) * 0.65)
            hi = max(np.max(x), np.max(y)) * 1.5
            ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, alpha=0.7)
            ax.scatter(np.clip(x, FLOOR, None), np.clip(y, FLOOR, None), s=15, alpha=0.65)
            ax.set_xscale("log")
            ax.set_yscale("log")
            # Keep only decade labels on the horizontal axis.  Matplotlib labels
            # minor log ticks when a panel spans less than one decade; in the
            # 5-regular, T=10 panel those labels overlap badly.
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.25, which="both")
            ax.text(
                0.04,
                0.96,
                f"med {100 * np.nanmedian(rel):+.0f}%\n{100 * np.mean(rel > 0):.0f}% improved",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
            )
            if ri == 0:
                ax.set_title(f"T={T:g}")
            if ci == 0:
                ax.set_ylabel(f"{spec['label']}\ncat. $P_{{top}}$")
            if ri == 2:
                ax.set_xlabel(f"{BASELINES[baseline]} $P_{{top}}$")
    fig.tight_layout()
    suffix = "" if baseline == "vanilla" else f"_vs_{baseline}"
    rho_tag = int(round(100 * rho_lo))
    fig.savefig(FIGURES_DIR / f"fig_fixed_order_scatter_rho{rho_tag:02d}{suffix}.pdf")
    plt.close(fig)


def main() -> None:
    rows = collect_rows()
    write_summary(rows)
    for rho_lo in THRESHOLDS:
        plot_scatter(rows, rho_lo=rho_lo, baseline="vanilla")
    plot_scatter(rows, rho_lo=0.95, baseline="problem")
    print(f"wrote figures to {FIGURES_DIR} and tables to {TABLES_DIR}")


if __name__ == "__main__":
    main()
