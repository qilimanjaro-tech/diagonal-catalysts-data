#!/usr/bin/env python3
"""Compare unit-peak Frobenius norms of Hamming catalysts and H_P.

For each saved k-regular Hamming-catalyst instance, this script compares

    ||C_m||_F / ||H_P||_F

after both operators are normalized to unit peak absolute coupling.  We use the
upper-triangular ZZ-coupling norm

    ||W||_F,edges = sqrt(sum_{i<j} W_ij^2),

which avoids double-counting symmetric matrix entries.  Multiplying both norms
by sqrt(2) to use the full symmetric matrix Frobenius norm would leave all
ratios unchanged.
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


RUNS = {
    "3reg_n20": {
        "label": "3-regular n=20",
        "pattern": str(DATA_DIR / "regular_graphs" / "*arr42019025*.json"),
        "selected_order": 4,
    },
    "4reg_n20": {
        "label": "4-regular n=20",
        "pattern": str(DATA_DIR / "regular_graphs" / "*arr42015981*.json"),
        "selected_order": 3,
    },
    "5reg_n20": {
        "label": "5-regular n=20",
        "pattern": str(DATA_DIR / "regular_graphs" / "*arr42016306*.json"),
        "selected_order": 2,
    },
}
ORDERS = [2, 3, 4, 5]


def load_instances(pattern: str) -> list[dict]:
    instances: list[dict] = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            instances.extend(json.load(f)["instances"])
    nmax = max(int(inst["n_qubits"]) for inst in instances)
    return [inst for inst in instances if int(inst["n_qubits"]) == nmax]


def edge_mass_unit_peak(Q: np.ndarray) -> tuple[float, float, int]:
    Q = np.asarray(Q, float)
    iu, ju = np.triu_indices(Q.shape[0], k=1)
    vals = Q[iu, ju]
    nz = np.abs(vals) > 1e-12
    peak = float(np.max(np.abs(vals[nz]))) if np.any(nz) else 0.0
    vals = vals / peak if peak > 0.0 else vals
    return float(np.sum(vals * vals)), peak, int(np.count_nonzero(np.abs(vals) > 1e-12))


def collect_rows() -> list[dict]:
    rows: list[dict] = []
    for group, spec in RUNS.items():
        instances = load_instances(spec["pattern"])
        for inst_idx, inst in enumerate(instances):
            hp_mass, hp_peak, hp_edges = edge_mass_unit_peak(np.asarray(inst["Q_matrix"], float))
            hp_frob = float(np.sqrt(hp_mass))
            for order in ORDERS:
                method = f"ham{order}_full"
                meta = inst["methods"][method]["catalyst_decomposition_meta"]
                cat_mass = float(meta["mass_full"])
                cat_new_mass = float(meta["mass_new"])
                cat_existing_mass = float(meta["mass_existing"])
                cat_frob = float(np.sqrt(cat_mass))
                cat_new_frob = float(np.sqrt(cat_new_mass))
                rows.append(
                    {
                        "group": group,
                        "label": spec["label"],
                        "instance": inst.get("instance_idx", inst_idx),
                        "seed": inst.get("seed"),
                        "n_qubits": int(inst["n_qubits"]),
                        "order": order,
                        "selected_for_paper": order == int(spec["selected_order"]),
                        "hp_peak_before_unit_norm": hp_peak,
                        "hp_edges": hp_edges,
                        "hp_mass_unit_peak": hp_mass,
                        "hp_frob_unit_peak": hp_frob,
                        "cat_mass_unit_peak": cat_mass,
                        "cat_frob_unit_peak": cat_frob,
                        "cat_new_mass_unit_peak": cat_new_mass,
                        "cat_new_frob_unit_peak": cat_new_frob,
                        "cat_existing_mass_unit_peak": cat_existing_mass,
                        "cat_existing_frob_unit_peak": float(np.sqrt(cat_existing_mass)),
                        "cat_edges": int(meta["edges_full"]),
                        "cat_new_edges": int(meta["edges_new"]),
                        "cat_existing_edges": int(meta["edges_existing"]),
                        "cat_over_hp_frob": cat_frob / hp_frob if hp_frob > 0 else np.nan,
                        "cat_new_over_hp_frob": cat_new_frob / hp_frob if hp_frob > 0 else np.nan,
                        "cat_over_hp_mass": cat_mass / hp_mass if hp_mass > 0 else np.nan,
                        "cat_new_over_hp_mass": cat_new_mass / hp_mass if hp_mass > 0 else np.nan,
                    }
                )
    return rows


def finite_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, float)
    arr = arr[np.isfinite(arr)]
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "mean": float(np.mean(arr)),
        "frac_lt_one": float(np.mean(arr < 1.0)),
        "frac_gt_one": float(np.mean(arr > 1.0)),
    }


def summarize(rows: list[dict]) -> list[dict]:
    summary: list[dict] = []
    for group, spec in RUNS.items():
        for order in ORDERS:
            subset = [r for r in rows if r["group"] == group and r["order"] == order]
            hp = finite_stats([r["hp_frob_unit_peak"] for r in subset])
            cat = finite_stats([r["cat_frob_unit_peak"] for r in subset])
            cat_new = finite_stats([r["cat_new_frob_unit_peak"] for r in subset])
            ratio = finite_stats([r["cat_over_hp_frob"] for r in subset])
            ratio_new = finite_stats([r["cat_new_over_hp_frob"] for r in subset])
            edges = finite_stats([r["cat_edges"] for r in subset])
            summary.append(
                {
                    "group": group,
                    "label": spec["label"],
                    "order": order,
                    "selected_for_paper": order == int(spec["selected_order"]),
                    "n": ratio["n"],
                    "hp_frob_median": hp["median"],
                    "cat_frob_median": cat["median"],
                    "cat_new_frob_median": cat_new["median"],
                    "cat_over_hp_frob_median": ratio["median"],
                    "cat_over_hp_frob_q25": ratio["q25"],
                    "cat_over_hp_frob_q75": ratio["q75"],
                    "frac_cat_frob_below_hp": ratio["frac_lt_one"],
                    "frac_cat_frob_above_hp": ratio["frac_gt_one"],
                    "cat_new_over_hp_frob_median": ratio_new["median"],
                    "frac_cat_new_frob_below_hp": ratio_new["frac_lt_one"],
                    "cat_edges_median": edges["median"],
                }
            )
    return summary


def write_tables(rows: list[dict], summary: list[dict]) -> None:
    with (TABLES_DIR / "per_instance_unit_peak_frobenius.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (TABLES_DIR / "summary_unit_peak_frobenius.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# Unit-Peak Frobenius Norm Comparison",
        "",
        "Norm convention: `sqrt(sum_{i<j} W_ij^2)` after normalizing each operator to peak `max|W_ij|=1`.",
        "The full symmetric-matrix Frobenius norm is larger by `sqrt(2)` for every operator, so all ratios are unchanged.",
        "Values below one mean the reinforced-problem control `C=H_P` has the larger ZZ-coupling norm.",
        "",
        "| graph | order | selected | median ||Hp|| | median ||C|| | median ||C_new|| | median ||C||/||Hp|| | IQR ratio | C below Hp | median ||C_new||/||Hp|| | C_new below Hp |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        selected = "yes" if row["selected_for_paper"] else ""
        lines.append(
            f"| {row['label']} | {row['order']} | {selected} | "
            f"{row['hp_frob_median']:.3f} | {row['cat_frob_median']:.3f} | "
            f"{row['cat_new_frob_median']:.3f} | {row['cat_over_hp_frob_median']:.3f} | "
            f"{row['cat_over_hp_frob_q25']:.3f}--{row['cat_over_hp_frob_q75']:.3f} | "
            f"{100 * row['frac_cat_frob_below_hp']:.0f}% | "
            f"{row['cat_new_over_hp_frob_median']:.3f} | "
            f"{100 * row['frac_cat_new_frob_below_hp']:.0f}% |"
        )
    (TABLES_DIR / "summary_unit_peak_frobenius.md").write_text("\n".join(lines) + "\n")


def plot_ratio(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2), sharey=True, constrained_layout=True)
    colors = ["#1d4ed8", "#059669", "#c2410c", "#7c3aed"]
    for ax, (group, spec) in zip(axes, RUNS.items()):
        data = [
            [r["cat_over_hp_frob"] for r in rows if r["group"] == group and r["order"] == order]
            for order in ORDERS
        ]
        parts = ax.violinplot(data, positions=ORDERS, widths=0.7, showmeans=False, showmedians=True)
        for body, color in zip(parts["bodies"], colors):
            body.set_facecolor(color)
            body.set_edgecolor("black")
            body.set_alpha(0.35)
        for key in ["cmedians", "cbars", "cmins", "cmaxes"]:
            parts[key].set_color("black")
            parts[key].set_linewidth(0.8)
        selected = int(spec["selected_order"])
        ax.axvspan(selected - 0.45, selected + 0.45, color="#fde68a", alpha=0.35, zorder=-1)
        ax.axhline(1.0, color="black", lw=1.0, ls="--")
        ax.set_xticks(ORDERS)
        ax.set_xlabel("path order $m$")
        ax.set_title(spec["label"])
        ax.grid(axis="y", alpha=0.25)
        ax.text(
            selected,
            0.54,
            "paper\norder",
            ha="center",
            va="bottom",
            fontsize=7,
            color="#78350f",
        )
    axes[0].set_ylabel(r"$\|C_m\|_{F,\mathrm{edges}} / \|H_P\|_{F,\mathrm{edges}}$")
    fig.savefig(FIGURES_DIR / "fig_unit_peak_frobenius_ratio.pdf")
    plt.close(fig)


def plot_absolute(summary: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2), sharey=True, constrained_layout=True)
    x = np.arange(len(ORDERS))
    width = 0.36
    for ax, (group, spec) in zip(axes, RUNS.items()):
        rows = [r for r in summary if r["group"] == group]
        hp = [r["hp_frob_median"] for r in rows]
        cat = [r["cat_frob_median"] for r in rows]
        ax.bar(x - width / 2, hp, width=width, label=r"$H_P$", color="#64748b", alpha=0.85)
        ax.bar(x + width / 2, cat, width=width, label=r"$C_m$", color="#2563eb", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([str(o) for o in ORDERS])
        ax.set_xlabel("path order $m$")
        ax.set_title(spec["label"])
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(r"median $\|\cdot\|_{F,\mathrm{edges}}$")
    axes[-1].legend(frameon=False, loc="upper left")
    fig.suptitle("Median unit-peak ZZ-coupling Frobenius norms")
    fig.savefig(FIGURES_DIR / "fig_unit_peak_frobenius_absolute.pdf")
    plt.close(fig)


def main() -> None:
    rows = collect_rows()
    summary = summarize(rows)
    write_tables(rows, summary)
    plot_ratio(rows)
    print(f"wrote figures to {FIGURES_DIR} and tables to {TABLES_DIR}")


if __name__ == "__main__":
    main()
