"""Per-instance scatter figures of the Supplemental Material from the exact runs (paper20_dyn.py, scheme s2_0.1).

    python3 scripts/plotting/paper20_fig_scatter.py [results dir] [output dir]
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
RES = sys.argv[1] if len(sys.argv) > 1 else "data/results_n20"; OUT = sys.argv[2] if len(sys.argv) > 2 else RES
R = pd.read_csv(os.path.join(RES, "paper20_runs.csv")); R = R[R.scheme == "s2_0.1"].copy(); R["d2"] = R.ham0 + R.ham1 + R.ham2
TIMES = (2.0, 6.0, 10.0); ORDER = {"k3": 4, "k4": 3, "k5": 2}; ROW = {"k3": "3-regular n=20", "k4": "4-regular n=20", "k5": "5-regular n=20"}


def panel(ax, x, y):
    x = np.asarray(x); y = np.asarray(y); rel = (y - x) / x
    ax.scatter(x, y, s=12, alpha=0.7, color="C0", edgecolors="none", zorder=3)
    lo = min(x.min(), y.min()) / 1.5; hi = min(1.2, max(x.max(), y.max()) * 1.5)
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, zorder=2); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.grid(True, which="both", alpha=0.3, lw=0.5); ax.set_aspect("equal"); ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.text(0.04, 0.96, f"med {100 * np.median(rel):+.0f}%\n{100 * np.mean(y > x):.0f}% improved", transform=ax.transAxes, ha="left", va="top", fontsize=7)


def figure(rows, obs, base, ylab, xlab, name):
    fig, axes = plt.subplots(len(rows), 3, figsize=(9.0, 2.75 * len(rows)))
    for i, (fam, arm, rlab) in enumerate(rows):
        for j, T in enumerate(TIMES):
            w = R[(R.fam == fam) & (R["T"] == T)].pivot(index="idx", columns="arm", values=obs); ax = axes[i, j]; panel(ax, w[base], w[arm])
            if i == 0: ax.set_title(f"T={T:g}", fontsize=10)
            if j == 0: ax.set_ylabel(f"{rlab}\ncat. {ylab}", fontsize=9)
            if i == len(rows) - 1: ax.set_xlabel(f"{xlab} {ylab}", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("wrote", name)


reg = [(f, f"m{ORDER[f]}", ROW[f]) for f in ("k3", "k4", "k5")]; sk = [("sk", f"m{m}", f"m={m}") for m in (2, 3, 4, 5)]
top = r"$P_{top}$"; ham = r"$P(\delta\leq2)$"
figure(reg, "p95", "vanilla", top, "vanilla", "fig_fixed_order_scatter_rho95.pdf")
figure(reg, "p90", "vanilla", top, "vanilla", "fig_fixed_order_scatter_rho90.pdf")
figure(reg, "p98", "vanilla", top, "vanilla", "fig_fixed_order_scatter_rho98.pdf")
figure(reg, "p95", "problem", top, r"$C=H_P$", "fig_fixed_order_scatter_rho95_vs_problem.pdf")
figure(reg, "d2", "vanilla", ham, "vanilla", "fig_hamming_delta_le2_scatter_vs_vanilla.pdf")
figure(reg, "d2", "problem", ham, r"$C=H_P$", "fig_hamming_delta_le2_scatter_vs_problem.pdf")
figure(sk, "p95", "vanilla", top, "vanilla", "fig_sk_scatter_rho95.pdf")
figure(sk, "d2", "vanilla", ham, "vanilla", "fig_sk_scatter_hamming_delta_le2_vs_vanilla.pdf")
