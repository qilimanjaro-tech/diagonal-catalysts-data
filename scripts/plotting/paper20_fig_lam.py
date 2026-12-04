"""Figure 4: ramp to H_P + lam*C^(m) at fixed Frobenius norm, 3-regular graphs, n = 20.

Same data and averages as paper20_lam_summary.py, which prints the numbers quoted in the text.
Rows: (a) probability of the ground state of H_P + lam C^(m), (b) probability of the ground state of H_P,
(c) probability of ending with E_P/E_GS >= 0.95. Tiles: sweep time T (vertical) x strength lam.
The ramp to H_P (lam = 0) is common to all orders and is shown once, in the grey column on the left; the four coloured blocks are
the path orders m = 2..5, with lam = inf (ramp to C^(m) alone) set apart on the right.
Colour intensity is proportional to the probability, on an absolute scale common to (a) and (b) and its own in (c); the ramp to
H_P uses the same scale in grey.
Every tile has a thin black border. Printed numbers (percent): the ramp to H_P, and the largest value of each order at each
sweep time (thick frame). The quantity of each row is written on the left.

    python3 scripts/plotting/paper20_fig_lam.py [results dir with paper20_lam_runs.csv] [output pdf]
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

RES = sys.argv[1] if len(sys.argv) > 1 else "data/results_n20"
OUTF = sys.argv[2] if len(sys.argv) > 2 else "fig_lam_heatmap_3reg_n20.pdf"
FAM = "k3"

# ------------------------------------------------------------------------------------------- data (as in paper20_lam_summary.py)
D = pd.read_csv(os.path.join(RES, "paper20_lam_runs.csv"))
D = D[D.fam == FAM]
full = D.groupby("idx").m.nunique()
keep = full[full == 5].index                                           # instances with every order done
D = D[D.idx.isin(keep)]
MEAN = D.groupby(["m", "lam", "T"])[["pgs_end", "pgs", "p95"]].mean()
LAMS = sorted(l for l in D[D.m > 0].lam.unique())                      # 1/8, 1/4, 1/2, 3/4, 1, inf
TS = sorted(D["T"].unique())
ORDERS = sorted(int(m) for m in D.m.unique() if m > 0)
QS = (("pgs_end", "(a)", r"$P[\mathrm{GS}(H_P+\lambda C^{(m)})]$"), ("pgs", "(b)", r"$P[\mathrm{GS}(H_P)]$"),
      ("p95", "(c)", r"$P(E_P/E_{\mathrm{GS}}\geq 0.95)$"))

BASE = {q: np.array([100 * MEAN.loc[(0, 0.0, T), q] for T in TS]) for q, _, _ in QS}                      # ramp to H_P, by T
Z = {q: {m: np.array([[100 * MEAN.loc[(m, l, T), q] for l in LAMS] for T in TS]) for m in ORDERS} for q, _, _ in QS}
VMAX_AB = max(max(Z[q][m].max() for m in ORDERS) for q in ("pgs_end", "pgs"))
VMAX = {"pgs_end": VMAX_AB, "pgs": VMAX_AB, "p95": max(Z["p95"][m].max() for m in ORDERS)}           # absolute scale; (a, b) share

# ---------------------------------------------------------------------------------------------------- style: as in Figs. 3 and 5
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
                     "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 300})
OC = {2: "#0072B2", 3: "#009E73", 4: "#E69F00", 5: "#D55E00"}               # order colours shared with Figs. 3 and 5
TINT = 0.06                                                                    # lightest tile: 6% tint
OC[0] = "#5a5a5a"                                                             # grey ramp for the ramp to H_P
CMAP = {m: LinearSegmentedColormap.from_list(f"c{m}", [tuple(1 - TINT * (1 - np.array(to_rgb(c)))), c]) for m, c in OC.items()}
XPOS = np.array([0, 1, 2, 3, 4, 5.35])                                         # gap before lam = inf
XLAB = ["1/8", "1/4", "1/2", "3/4", "1", r"$\infty$"]
W, H = 1.0, 1.0                                                               # tiles touch; black borders separate them


def fmt(v):
    return f"{v:.0f}" if v >= 9.95 else (f"{v:.1f}" if v >= 0.995 else f"{v:.2f}")


def ink(rgb):
    rgb = to_rgb(rgb)
    return "white" if float(np.array(rgb[:3]) @ np.array([0.299, 0.587, 0.114])) < 0.5 else "#1a1a1a"


def tile(ax, x, y, col, text=None, frame=False):
    ax.add_patch(Rectangle((x - W / 2, y - H / 2), W, H, facecolor=col, edgecolor="black", lw=0.45, zorder=1))
    if frame:                                                          # largest value: thicker frame
        ax.add_patch(Rectangle((x - W / 2, y - H / 2), W, H, fill=False, ec="black", lw=1.25, zorder=3, joinstyle="miter"))
    if text is not None:
        ax.text(x, y, text, ha="center", va="center", fontsize=7.4, color=ink(col), zorder=4)


def frame_axes(ax, xlim):
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.53, len(TS) - 0.47)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=2, labelsize=7)


# ------------------------------------------------------------------------------------------------------------------------- figure
fig = plt.figure(figsize=(7.4, 4.1))
gs = GridSpec(len(QS), 1 + len(ORDERS), width_ratios=[1.0] + [6.3] * len(ORDERS), left=0.13, right=0.99, top=0.925,
              bottom=0.1, hspace=0.14, wspace=0.05)
for i, (q, letter, name) in enumerate(QS):
    last = i == len(QS) - 1
    # ramp to H_P (lam = 0), shown once per row
    ax0 = fig.add_subplot(gs[i, 0])
    for y, T in enumerate(TS):
        tile(ax0, 0, y, CMAP[0](BASE[q][y] / VMAX[q]), fmt(BASE[q][y]))
    frame_axes(ax0, (-0.53, 0.53))
    ax0.set_xticks([0])
    ax0.set_xticklabels(["0"] if last else [])
    ax0.set_yticks(range(len(TS)))
    ax0.set_yticklabels([f"{T:g}" for T in TS])
    ax0.set_ylabel(r"$T$", fontsize=8, labelpad=3)
    ax0.text(-1.95, 0.5, name, transform=ax0.transAxes, fontsize=7.3, rotation=90, ha="center", va="center")   # quantity
    ax0.text(-2.55, 0.5, letter, transform=ax0.transAxes, fontsize=9, ha="right", va="center")
    if i == 0:
        ax0.set_title(r"$H_P$", fontsize=9, pad=4)
    # the four orders
    for j, m in enumerate(ORDERS):
        ax = fig.add_subplot(gs[i, 1 + j])
        Zm = Z[q][m]
        for y in range(len(TS)):
            xmax = int(np.argmax(Zm[y]))
            for x in range(len(LAMS)):
                col = CMAP[m](Zm[y, x] / VMAX[q])
                tile(ax, XPOS[x], y, col, fmt(Zm[y, x]) if x == xmax else None, frame=x == xmax)
        frame_axes(ax, (XPOS[0] - 0.53, XPOS[-1] + 0.53))
        ax.set_xticks(XPOS)
        ax.set_xticklabels(XLAB if last else [])
        ax.set_yticks([])
        if i == 0:
            ax.set_title(rf"$m={m}$", fontsize=9, pad=4)
        if last:
            ax.text(XPOS[2], -0.155, r"$\lambda$", transform=ax.get_xaxis_transform(), fontsize=10, ha="center", va="top")

fig.savefig(OUTF)
fig.savefig(os.path.splitext(OUTF)[0] + ".png", dpi=300)
print("wrote", OUTF)
