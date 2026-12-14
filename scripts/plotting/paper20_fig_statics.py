"""Figure 3: statics of H_P + C^(m) on 3-regular graphs, top row n = 20, bottom row n = 1024 (labels and style as in Fig. 5).

Left column: shell separation xi_d of H_P + C^(m) relative to that of H_P, about the ground state (n = 20) or the best state found
(n = 1024); line = mean over instances, band = 10th-90th percentile of the instances. xi_d separates shells d and d + 1; at n = 20 it
is plotted for d = 0 .. n/2 (at d = n/2 the ratio equals that at n/2 - 1, since shell n/2 + 1 has the statistics of shell n/2 - 1),
at n = 1024 for d = 1 .. n/2 - 1. The hatched zone marks a ratio below one,
where the catalysed landscape separates the shells worse than H_P.
Right column: displacement per spin against lam. Solid: Hamming distance to the ground state of H_P + lam C^(m) (n = 20 only).
Dashed: distance to the local minimum reached by single-spin descent. Line = mean, band = 95% bootstrap interval of the mean.

    python3 scripts/plotting/paper20_fig_statics.py [dir with the three inputs] [output pdf]
Inputs: paper20_statics_fig_k3.npz, ref_profile_k3.npz, manifold_relax.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

SRC = sys.argv[1] if len(sys.argv) > 1 else "."
OUTF = sys.argv[2] if len(sys.argv) > 2 else "fig_statics_n20_n1024.pdf"

# ----------------------------------------------------------------------------------------- style: same rcParams and labels as Fig. 5
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
                     "font.size": 8, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                     "ytick.right": True, "pdf.fonttype": 42, "savefig.dpi": 300, "hatch.linewidth": 0.4})
OC = {2: "#0072B2", 3: "#009E73", 4: "#E69F00", 5: "#D55E00"}      # order colours shared with Figs. 4 and 5
LAB = {m: f"order {m}" for m in OC}                                  # legend labels as in Fig. 5
HALO = [pe.Stroke(linewidth=2.4, foreground="white"), pe.Normal()]   # white rim keeps crossing lines legible
ZONE_FILL, ZONE_HATCH, ZONE_TEXT = "#f4f4f4", "#c8c8c8", "0.25"      # the xi-ratio < 1 zone and its labels
rng = np.random.default_rng(0)


def band(ax, x, D, col, ls="-", marker="o", filled=True, markevery=None, spread=False, z=3):
    """Mean over instances (rows of D). Band: 10th-90th percentile of the instances (spread) or 95% bootstrap interval of the mean."""
    if spread:
        lo, hi = np.percentile(D, 10, 0), np.percentile(D, 90, 0)
    else:
        bs = D[rng.integers(0, len(D), (4000, len(D)))].mean(1)
        lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    ax.fill_between(x, lo, hi, color=col, alpha=0.11 if spread else 0.20, lw=0, zorder=1)
    y = D.mean(0)
    kw = dict(dashes=(3.2, 1.6)) if ls == "--" else {}
    ax.plot(x, y, color=col, lw=1.4, ls=ls, zorder=z, path_effects=HALO, solid_capstyle="round", dash_capstyle="round", **kw)
    ax.plot(x, y, ls="none", zorder=z + 0.5, marker=marker, ms=3.2, mfc=col if filled else "white",
            mec="white" if filled else col, mew=0.7 if filled else 0.9, markevery=markevery)


def ratio_zone(ax, ymin):
    """Hatched zone below ratio 1 (catalyst separates the shells worse than H_P), the reference line, and labels on both sides of it."""
    ax.axhspan(ymin, 1.0, facecolor=ZONE_FILL, edgecolor=ZONE_HATCH, hatch="////", lw=0, zorder=0.6)   # above the grid
    ax.axhline(1.0, color="black", lw=0.6, alpha=0.7, zorder=2)
    y1 = ax.transLimits.transform((0, 1.0))[1]                         # height of the line in axes coordinates
    tk = dict(transform=ax.transAxes, ha="right", fontsize=7.6, color=ZONE_TEXT, zorder=6)
    ax.text(0.975, y1 + 0.022, r"$\uparrow$ better separated than $H_P$", va="bottom", **tk)
    ax.text(0.975, y1 - 0.026, r"$\downarrow$ worse separated than $H_P$", va="top",
            bbox=dict(boxstyle="square,pad=0.2", fc=ZONE_FILL, ec="none"), **tk)


# ------------------------------------------------------------------------------------------------------------------------------ data
S = np.load(os.path.join(SRC, "paper20_statics_fig_k3.npz"))
P = np.load(os.path.join(SRC, "ref_profile_k3.npz"))
R = pd.read_csv(os.path.join(SRC, "manifold_relax.csv"))
R = R[R.k == 3]
orders = [int(m) for m in S["orders"]]
lam20 = S["lams"]
lamL = np.array(sorted(R.lam.unique()))
nL = 2 * (len(P["d"]) + 1)
ME = slice(1, None, 2)                                                 # markers at lam = 0.1, 0.2, ..., 1
x20 = np.arange(0, 11) / 20                                            # d = 0 .. n/2
xL = P["d"] / nL
MEL = [int(np.argmin(np.abs(xL - v))) for v in x20]                    # markers at the same d/n as the n = 20 points

# ---------------------------------------------------------------------------------------------------------------------------- figure
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.9))
for mi, m in enumerate(orders):
    z = 3 + mi
    band(ax[0, 0], x20, S["xi"][:, mi + 1] / S["xi"][:, 0], OC[m], spread=True, z=z)
    band(ax[1, 0], xL, P["G"][:, mi].astype(float), OC[m], markevery=MEL, spread=True, z=z)
    band(ax[0, 1], lam20, S["dist"][:, mi] / 20, OC[m], markevery=ME, z=z)
    band(ax[0, 1], lam20, S["relax"][:, mi] / 20, OC[m], ls="--", filled=False, markevery=ME, z=z)
    band(ax[1, 1], lamL, R[R.m == m].pivot(index="idx", columns="lam", values="dist")[list(lamL)].values / nL, OC[m],
         ls="--", filled=False, markevery=ME, z=z)

# left column: shell separation ratio
ax[0, 0].set_ylim(0.6, 2.85)                                           # full 10th-90th band (the n = 20 spread spans 0.68-2.77)
ax[0, 0].set_yticks([0.8, 1.2, 1.6, 2.0, 2.4, 2.8])
ax[1, 0].set_ylim(0.7, 2.15)
ax[1, 0].set_yticks([0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
for a in ax[:, 0]:
    a.set_xlim(0, 0.5)
    a.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    a.set_xlabel(r"$d/n$", fontsize=8)
    a.set_ylabel(r"$\xi_d(H_P+C^{(m)})\,/\,\xi_d(H_P)$", fontsize=8)
    ratio_zone(a, a.get_ylim()[0])

# right column: displacement
for a in ax[:, 1]:
    a.set_xlim(0, 1.0)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1])
    a.set_xlabel(r"$\lambda$", fontsize=8)
    a.set_ylabel(r"displacement per spin", fontsize=8)
ax[0, 1].set_ylim(0, 0.16)
ax[1, 1].set_ylim(0, 0.025)

# titles, grid and ticks as in Fig. 5
for a, t, nn in zip(ax.ravel(), "abcd", (20, 20, nL, nL)):
    a.grid(alpha=0.3, lw=0.4)
    a.set_axisbelow(True)
    a.tick_params(labelsize=7, length=2.5)
    a.set_title(rf"({t})  $n={nn}$", fontsize=9)

# legends inside the panels, frameless, as in Fig. 5
h_ord = [Line2D([], [], color=OC[m], lw=1.4, marker="o", ms=3.2, mfc=OC[m], mec="white", mew=0.7, label=LAB[m]) for m in orders]
ax[0, 0].legend(handles=h_ord, fontsize=7, loc="upper left", ncol=2, frameon=False, columnspacing=1.0, handlelength=1.8)
h_sty = [Line2D([], [], color="0.3", lw=1.3, marker="o", ms=3.2, mfc="0.3", mec="white", mew=0.7, label="ground state"),
         Line2D([], [], color="0.3", lw=1.3, ls="--", dashes=(3.2, 1.6), marker="o", ms=3.2, mfc="white", mec="0.3", mew=0.9,
                label="descent")]
ax[1, 1].legend(handles=h_sty, fontsize=7, loc="upper left", frameon=False, handlelength=2.2)

fig.tight_layout(w_pad=1.6, h_pad=1.0)
fig.savefig(OUTF)
fig.savefig(os.path.splitext(OUTF)[0] + ".png", dpi=300)
print("wrote", OUTF)
