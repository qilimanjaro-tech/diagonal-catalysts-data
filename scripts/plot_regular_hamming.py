#!/usr/bin/env python3
"""Relative improvement diagnostics for near-GS Hamming mass.

Observable:
    P_delta2 = P(Hamming distance to the nearest ground state <= 2).

The order choice is fixed by graph family, matching the non-post-hoc
presentation used for the rho-threshold plots:
    3-regular -> order 4, 4-regular -> order 3, 5-regular -> order 2.

Both vanilla and C=Hp are used as baselines.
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
import numpy as np


DELTA_MAX = 2
FLOOR = 1e-4
BASELINES = {
    "vanilla": "vanilla",
    "problem": r"$C=H_p$",
}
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


def load_instances(pattern: str) -> list[dict]:
    instances: list[dict] = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            instances.extend(json.load(f)["instances"])
    nmax = max(int(inst["n_qubits"]) for inst in instances)
    return [inst for inst in instances if int(inst["n_qubits"]) == nmax]


def hamming_mass(inst: dict, method: str, ti: int) -> float:
    hist = np.asarray(inst["methods"][method]["hamming_hist_per_T"], float)[ti]
    return float(hist[: DELTA_MAX + 1].sum())


def finite_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "n": 0,
            "median": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "p05": np.nan,
            "p95": np.nan,
            "mean": np.nan,
            "frac_pos": np.nan,
        }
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
            for baseline in BASELINES:
                for inst_idx, inst in enumerate(instances):
                    base = hamming_mass(inst, baseline, ti)
                    cat = hamming_mass(inst, spec["method"], ti)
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
                            "delta_max": DELTA_MAX,
                            "baseline_mass": base,
                            "catalyst_mass": cat,
                            "abs_delta": cat - base,
                            "rel_delta": (cat - base) / base if base > 0 else np.nan,
                        }
                    )
    return rows


def write_outputs(rows: list[dict]) -> list[dict]:
    with (TABLES_DIR / "hamming_delta_le2_per_instance.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary_rows: list[dict] = []
    for group, spec in RUNS.items():
        for baseline in BASELINES:
            for T in sorted({r["T"] for r in rows if r["group"] == group}):
                subset = [
                    r
                    for r in rows
                    if r["group"] == group
                    and r["baseline"] == baseline
                    and abs(r["T"] - T) < 1e-12
                ]
                rel = finite_stats([r["rel_delta"] for r in subset])
                absd = finite_stats([r["abs_delta"] for r in subset])
                base = finite_stats([r["baseline_mass"] for r in subset])
                cat = finite_stats([r["catalyst_mass"] for r in subset])
                summary_rows.append(
                    {
                        "group": group,
                        "label": spec["label"],
                        "method_label": spec["method_label"],
                        "baseline": baseline,
                        "T": T,
                        "delta_max": DELTA_MAX,
                        "n_instances": len(subset),
                        "n_rel_defined": rel["n"],
                        "baseline_median": base["median"],
                        "catalyst_median": cat["median"],
                        "abs_delta_median": absd["median"],
                        "rel_delta_median": rel["median"],
                        "rel_delta_q25": rel["q25"],
                        "rel_delta_q75": rel["q75"],
                        "rel_delta_p05": rel["p05"],
                        "rel_delta_p95": rel["p95"],
                        "frac_improved": float(np.mean([r["abs_delta"] > 0 for r in subset])),
                    }
                )

    with (TABLES_DIR / "hamming_delta_le2_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    lines = [
        "# Relative Improvement in Near-GS Hamming Mass",
        "",
        f"Observable: `P(delta <= {DELTA_MAX})`, where delta is Hamming distance to the nearest ground state.",
        "Order choice is fixed by family: 3-reg order 4, 4-reg order 3, 5-reg order 2.",
        "Relative improvement is undefined when the selected baseline has zero sampled mass; `n_rel_defined` reports the number of finite ratios.",
        "",
        "| graph | order | baseline | T | baseline median | catalyst median | median abs delta | median relative | IQR relative | improved | n rel |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        rel_text = "n/a" if not np.isfinite(row["rel_delta_median"]) else f"{100 * row['rel_delta_median']:+.0f}%"
        iqr_text = (
            "n/a"
            if not np.isfinite(row["rel_delta_q25"])
            else f"{100 * row['rel_delta_q25']:+.0f}% to {100 * row['rel_delta_q75']:+.0f}%"
        )
        lines.append(
            f"| {row['label']} | {row['method_label']} | {BASELINES[row['baseline']]} | {row['T']:g} | "
            f"{row['baseline_median']:.4f} | {row['catalyst_median']:.4f} | "
            f"{row['abs_delta_median']:+.4f} | {rel_text} | {iqr_text} | "
            f"{100 * row['frac_improved']:.0f}% | {row['n_rel_defined']}/{row['n_instances']} |"
        )
    (TABLES_DIR / "hamming_delta_le2_summary.md").write_text("\n".join(lines) + "\n")
    return summary_rows


def plot_scatter(rows: list[dict], baseline: str) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(9.0, 8.2), sharex=False, sharey=False)
    for ri, (group, spec) in enumerate(RUNS.items()):
        for ci, T in enumerate([2.0, 6.0, 10.0]):
            subset = [
                r
                for r in rows
                if r["group"] == group
                and r["baseline"] == baseline
                and abs(r["T"] - T) < 1e-12
            ]
            x = np.asarray([r["baseline_mass"] for r in subset], float)
            y = np.asarray([r["catalyst_mass"] for r in subset], float)
            rel = np.asarray([r["rel_delta"] for r in subset], float)
            ax = axes[ri, ci]
            positive = np.concatenate([x[x > 0], y[y > 0]])
            lo = FLOOR if positive.size == 0 else max(FLOOR, float(np.min(positive)) * 0.65)
            hi = max(float(np.max(x)), float(np.max(y)), FLOOR) * 1.5
            ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, alpha=0.7)
            ax.scatter(np.clip(x, FLOOR, None), np.clip(y, FLOOR, None), s=15, alpha=0.65)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.25, which="both")
            ax.text(
                0.04,
                0.96,
                f"med {100 * np.nanmedian(rel):+.0f}%\n{100 * np.mean(y > x):.0f}% improved",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
            )
            if ri == 0:
                ax.set_title(f"T={T:g}")
            if ci == 0:
                ax.set_ylabel(f"{spec['label']}\ncat. $P(\\delta\\leq2)$")
            if ri == 2:
                ax.set_xlabel(f"{BASELINES[baseline]} $P(\\delta\\leq2)$")
    fig.tight_layout()
    safe = baseline.replace("_", "-")
    fig.savefig(FIGURES_DIR / f"fig_hamming_delta_le2_scatter_vs_{safe}.pdf")
    plt.close(fig)


def plot_relative_summary(summary_rows: list[dict]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.8), sharey="row", constrained_layout=True)
    colors = {"3reg_n20": "#2563eb", "4reg_n20": "#059669", "5reg_n20": "#c2410c"}
    groups = list(RUNS)
    width = 0.22
    for ri, baseline in enumerate(BASELINES):
        for ci, T in enumerate([2.0, 6.0, 10.0]):
            ax = axes[ri, ci]
            for gi, group in enumerate(groups):
                row = next(
                    r
                    for r in summary_rows
                    if r["group"] == group and r["baseline"] == baseline and abs(r["T"] - T) < 1e-12
                )
                med = row["rel_delta_median"]
                q25 = row["rel_delta_q25"]
                q75 = row["rel_delta_q75"]
                if not np.isfinite(med):
                    continue
                ax.bar(
                    gi,
                    100 * med,
                    width=0.65,
                    color=colors[group],
                    alpha=0.82,
                    edgecolor="black",
                    linewidth=0.4,
                )
                ax.errorbar(
                    gi,
                    100 * med,
                    yerr=[[100 * (med - q25)], [100 * (q75 - med)]],
                    fmt="none",
                    ecolor="black",
                    elinewidth=0.8,
                    capsize=3,
                )
                ax.text(
                    gi,
                    100 * med,
                    f"{100 * row['frac_improved']:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=0,
                )
            ax.axhline(0, color="black", lw=0.8)
            ax.grid(axis="y", alpha=0.25)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels([RUNS[g]["label"].replace(" n=20", "") for g in groups], rotation=25, ha="right")
            if ri == 0:
                ax.set_title(f"T={T:g}")
            if ci == 0:
                ax.set_ylabel(f"vs {BASELINES[baseline]}\nmedian relative gain (%)")
    fig.suptitle(rf"Relative improvement of near-GS Hamming mass $P(\delta\leq{DELTA_MAX})$")
    fig.savefig(FIGURES_DIR / "fig_hamming_delta_le2_relative_summary.pdf")
    plt.close(fig)


def main() -> None:
    rows = collect_rows()
    write_outputs(rows)
    for baseline in BASELINES:
        plot_scatter(rows, baseline)
    print(f"wrote figures to {FIGURES_DIR} and tables to {TABLES_DIR}")


if __name__ == "__main__":
    main()
