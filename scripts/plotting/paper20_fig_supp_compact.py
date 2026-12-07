"""Figs. S1-S5 of the Supplemental Material (they replace Figs. S1-S9 and Tables S1-S2 of the first revision), in the style of the main text.

Style shared with Figs. 3-5 (paper20_fig_statics.py, paper20_fig_lam.py, paper20_fig_results.py): Computer Modern, ticks inside on
all four sides, light grid, Okabe-Ito order colours (order 2 blue, 3 green, 4 orange, 5 vermilion). As in Fig. 4, the sweep time is
encoded by the lightness of the order colour (light T = 2, dark T = 10), and, as in Fig. 3, the hatched zone marks the side of the
reference where the catalyst does worse.

Reads the exact runs (paper20_dyn.py, scheme s2_0.1) and writes:

    fig_supp_paired_scatter.pdf      Fig. S1: per-instance catalyzed vs uncatalyzed, all sweep times overlaid (2 x 4 panels)
    fig_supp_gain_distributions.pdf  Fig. S2: distribution of the paired ratio P_cat/P_base, every observable and baseline (2 x 4)
    fig_supp_sk_orders.pdf           Fig. S3: complete graph, all path orders m = 2-5 (1 x 2)
    fig_supp_frobenius.pdf           Fig. S4: catalyst-to-problem Frobenius ratio (reads per_instance_unit_peak_frobenius.csv,
                                     written by plot_frobenius.py)
    fig_supp_gain_tiles.pdf          Fig. S5: median paired gains as tiles, in the style of Fig. 4
    table_supp_paired_gains.tex      the same medians as a LaTeX table, with the thresholds 0.90 and 0.98 (not in the manuscript)

    python3 scripts/plotting/paper20_fig_supp_compact.py [results dir] [output dir]
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

RES = sys.argv[1] if len(sys.argv) > 1 else "data/results_n20"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
os.makedirs(OUT, exist_ok=True)

R = pd.read_csv(os.path.join(RES, "paper20_runs.csv"))
R = R[R.scheme == "s2_0.1"].copy()
R["d2"] = R.ham0 + R.ham1 + R.ham2

TIMES = (2.0, 6.0, 10.0)
FAMS = ("k3", "k4", "k5", "sk")
ORDER = {"k3": 4, "k4": 3, "k5": 2, "sk": 2}                       # fixed orders of the main text; m = 2 on the complete graph
FAMLAB = {"k3": "3-regular", "k4": "4-regular", "k5": "5-regular", "sk": "complete"}
OBS = ("p90", "p95", "p98", "d2")
OBSLAB = {"p90": r"$P_{0.90}$", "p95": r"$P_{0.95}$", "p98": r"$P_{0.98}$", "d2": r"$P(\delta\leq 2)$"}
BASELAB = {"vanilla": "uncatalyzed", "problem": r"$C=H_P$"}
YLIM = (8e-3, 40.0)

# ---------------------------------------------------------------------------------------------------- style: as in Figs. 3-5
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
                     "font.size": 8, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                     "ytick.right": True, "pdf.fonttype": 42, "savefig.dpi": 300, "hatch.linewidth": 0.4})
OC = {2: "#0072B2", 3: "#009E73", 4: "#E69F00", 5: "#D55E00", 0: "#5a5a5a"}   # order colours shared with Figs. 3-5; grey for legends
LAB = {m: f"order {m}" for m in (2, 3, 4, 5)}
TPOS = {2.0: 0.38, 6.0: 0.68, 10.0: 1.0}                                        # position on the white -> order-colour ramp
ZONE_FILL, ZONE_HATCH, ZONE_TEXT = "#f4f4f4", "#c8c8c8", "0.25"                  # hatched "worse" zone, as in Fig. 3


def shade(m, T):
    """Order colour at the lightness of sweep time T (ramp from white, as the tiles of Fig. 4)."""
    c = np.array(to_rgb(OC[m])); t = TPOS[T]
    return tuple(1 - t * (1 - c))


def ink(m, T):
    """Readable text colour of the same hue: darker than the fill."""
    c = np.array(to_rgb(OC[m])); t = 0.55 + 0.45 * (TPOS[T] - 0.38) / 0.62
    return tuple(0.82 * (1 - t * (1 - c)))


def finish(ax):
    ax.grid(alpha=0.3, lw=0.4)
    ax.tick_params(labelsize=7, length=2.5, which="major")
    ax.tick_params(length=1.5, which="minor")


def paired(fam, arm, base, obs, T):
    """Per-instance (baseline, catalyzed) values on the same instances."""
    w = R[(R.fam == fam) & (R["T"] == T)].pivot(index="idx", columns="arm", values=obs)
    return w[base].to_numpy(), w[arm].to_numpy()


def stats(x, y):
    ok = x > 0
    r = y[ok] / x[ok]
    return dict(r=r, med=np.median(r) - 1, imp=np.mean(y > x), n0=int((~ok).sum()))


def worse_zone(ax, lo, hi=1.0):
    ax.axhspan(lo, hi, facecolor=ZONE_FILL, edgecolor=ZONE_HATCH, hatch="////", lw=0, zorder=0.6)
    ax.axhline(1.0, color="black", lw=0.6, alpha=0.7, zorder=2)


def ratio_axis(ax, ylim=YLIM, ticks=(0.01, 0.1, 0.5, 1, 2, 5, 10, 30)):
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    worse_zone(ax, ylim[0])


def kde_log(r, grid):
    """Gaussian KDE of log10(r) on grid (Silverman bandwidth); numpy only."""
    z = np.log10(r)
    h = 1.06 * min(z.std(), (np.quantile(z, 0.75) - np.quantile(z, 0.25)) / 1.34) * z.size ** -0.2
    d = np.exp(-0.5 * ((grid[:, None] - z[None, :]) / h) ** 2).sum(1)
    return d / d.max()


def violin(ax, xc, r, m, T, half=0.105, logscale=True):
    """Violin over the instances, IQR bar and median dot."""
    if logscale:
        g = np.linspace(np.log10(r.min()), np.log10(r.max()), 200); y = 10 ** g; d = half * kde_log(r, g)
    else:
        y = np.linspace(r.min(), r.max(), 200)
        d = np.exp(-0.5 * ((y[:, None] - r[None, :]) / (1.06 * r.std() * r.size ** -0.2)) ** 2).sum(1); d = half * d / d.max()
    ax.fill_betweenx(y, xc - d, xc + d, color=shade(m, T), lw=0, zorder=3)
    ax.plot(np.r_[xc - d, (xc + d)[::-1], xc - d[0]], np.r_[y, y[::-1], y[0]], color=OC[m], lw=0.5, zorder=3.2)
    q1, md, q3 = np.quantile(r, [0.25, 0.5, 0.75])
    ax.plot([xc, xc], [q1, q3], color="black", lw=1.6, zorder=4, solid_capstyle="butt")
    ax.plot([xc], [md], ls="none", marker="o", ms=3.0, mfc="white", mec="black", mew=0.7, zorder=5)
    return md


def group(ax, x0, fam, arm, base, obs, m, width=0.25, label_y=None, fs=7.0):
    """Three sweep times side by side at x0."""
    for k, T in enumerate(TIMES):
        s = stats(*paired(fam, arm, base, obs, T))
        xc = x0 + (k - 1) * width
        violin(ax, xc, s["r"], m, T)
        if label_y is not None:
            ax.text(xc, label_y, f"{100 * s['imp']:.0f}", ha="center", va="bottom", fontsize=fs, color=ink(m, T), zorder=6)


def legend(fig, orders, y=1.0, stats_key=True):
    h = [Line2D([], [], color=OC[m], lw=4.5, solid_capstyle="butt") for m in orders]
    lab = [LAB[m] for m in orders]
    h += [Patch(facecolor=shade(0, T), edgecolor=OC[0], lw=0.5) for T in TIMES]
    lab += [f"$T={T:g}$" for T in TIMES]
    if stats_key:
        h += [Line2D([], [], color="black", lw=1.6, marker="o", ms=3.0, mfc="white", mec="black", mew=0.7)]
        lab += ["median, interquartile range"]
    fig.legend(h, lab, loc="upper center", ncol=len(h), frameon=False, bbox_to_anchor=(0.5, y), fontsize=7,
               handlelength=1.5, columnspacing=1.2, handletextpad=0.5)


# --------------------------------------------------------------------------------------------------------------------
# Figure S1: per-instance scatter, all sweep times overlaid; rows = observable, columns = family
# --------------------------------------------------------------------------------------------------------------------
TMARK = {2.0: "o", 6.0: "s", 10.0: "^"}                                       # S1: marker shape per sweep time


def scat_fill(m, T):
    """S1 fills: wider lightness range than the violins, T = 10 darker than the base colour."""
    c = np.array(to_rgb(OC[m]))
    return {2.0: tuple(1 - 0.30 * (1 - c)), 6.0: tuple(c), 10.0: tuple(0.55 * c)}[T]


def fig_scatter():
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.3))
    for i, obs in enumerate(("p95", "d2")):
        for j, fam in enumerate(FAMS):
            ax = axes[i, j]; m = ORDER[fam]; arm = f"m{m}"
            allv = np.concatenate([np.r_[paired(fam, arm, "vanilla", obs, T)].ravel() for T in TIMES])
            lo, hi = allv.min() / 1.6, 1.15
            ax.fill_between([lo, hi], [lo, lo], [lo, hi], facecolor=ZONE_FILL, edgecolor=ZONE_HATCH, hatch="////", lw=0, zorder=0.6)
            ax.plot([lo, hi], [lo, hi], color="black", lw=0.6, alpha=0.7, zorder=2)
            for T in TIMES:
                x, y = paired(fam, arm, "vanilla", obs, T)
                ax.plot(x, y, ls="none", marker=TMARK[T], ms=2.9 if T != 10 else 3.2, mfc=scat_fill(m, T),
                        mec=OC[m] if T == 2 else "white", mew=0.45 if T == 2 else 0.3, alpha=0.9, zorder=3 + TIMES.index(T),
                        rasterized=True)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
            ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
            finish(ax)
            letter = "abcdefgh"[4 * i + j]
            ax.set_title(f"({letter})  {FAMLAB[fam]}, order {m}", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"catalyzed {OBSLAB[obs]}", fontsize=8)
            ax.set_xlabel(f"uncatalyzed {OBSLAB[obs]}", fontsize=8, labelpad=1)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.5, h_pad=1.4)
    h = [Line2D([], [], color=OC[mm], lw=4.5, solid_capstyle="butt") for mm in (2, 3, 4)]
    lab = [LAB[mm] for mm in (2, 3, 4)]
    h += [Line2D([], [], ls="none", marker=TMARK[T], ms=4.2, mfc=scat_fill(0, T), mec=OC[0] if T == 2 else "white", mew=0.5)
          for T in TIMES]
    lab += [f"$T={T:g}$" for T in TIMES]
    fig.legend(h, lab, loc="upper center", ncol=len(h), frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=7,
               handlelength=1.5, columnspacing=1.2, handletextpad=0.5)
    fig.savefig(os.path.join(OUT, "fig_supp_paired_scatter.pdf"), dpi=400); plt.close(fig)
    print("wrote fig_supp_paired_scatter.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure S2: paired-ratio distributions; rows = baseline, columns = observable, groups = family
# --------------------------------------------------------------------------------------------------------------------
def fig_distributions():
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.6), sharey=True)
    for i, base in enumerate(("vanilla", "problem")):
        for j, obs in enumerate(OBS):
            ax = axes[i, j]
            ratio_axis(ax)
            for g, fam in enumerate(FAMS):
                group(ax, g, fam, f"m{ORDER[fam]}", base, obs, ORDER[fam])
            ax.axvline(2.5, color="0.6", lw=0.5, ls=":", zorder=1)          # sparse families | complete graph
            ax.set_xlim(-0.5, 3.5); ax.set_xticks(range(4))
            ax.set_xticklabels(["3-reg", "4-reg", "5-reg", "compl."] if i == 1 else [])
            ax.tick_params(axis="x", which="both", top=False, bottom=False)
            finish(ax); ax.grid(False, axis="x")
            ax.set_title(f"({'abcdefgh'[4 * i + j]})  {OBSLAB[obs]}", fontsize=9)
            if j == 0:
                ax.set_ylabel(r"$P^{\mathrm{cat}}/P^{\mathrm{base}}$" + f",  baseline: {BASELAB[base]}", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.4, h_pad=0.6)
    legend(fig, (2, 3, 4))
    fig.savefig(os.path.join(OUT, "fig_supp_gain_distributions.pdf"), dpi=400); plt.close(fig)
    print("wrote fig_supp_gain_distributions.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure S3: complete graph, every path order; columns = observable (uncatalyzed baseline)
# --------------------------------------------------------------------------------------------------------------------
def fig_sk_orders():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), sharey=True)
    for j, obs in enumerate(("p95", "d2")):
        ax = axes[j]
        ratio_axis(ax, ylim=(0.02, 3.5), ticks=(0.05, 0.1, 0.2, 0.5, 1, 2, 3))
        for g, m in enumerate((2, 3, 4, 5)):
            group(ax, g, "sk", f"m{m}", "vanilla", obs, m, label_y=0.022, fs=7.5)
        ax.set_xlim(-0.5, 3.5); ax.set_xticks(range(4)); ax.set_xticklabels([f"order {m}" for m in (2, 3, 4, 5)])
        ax.tick_params(axis="x", which="both", top=False, bottom=False)
        finish(ax); ax.grid(False, axis="x")
        ax.set_title(f"({'ab'[j]})  complete graph, {OBSLAB[obs]}", fontsize=9)
        if j == 0:
            ax.set_ylabel(r"$P^{\mathrm{cat}}/P^{\mathrm{base}}$" + ",  baseline: uncatalyzed", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    legend(fig, (2, 3, 4, 5))
    fig.savefig(os.path.join(OUT, "fig_supp_sk_orders.pdf"), dpi=400); plt.close(fig)
    print("wrote fig_supp_sk_orders.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure S4: Frobenius-norm ratio (data from plot_frobenius.py)
# --------------------------------------------------------------------------------------------------------------------
def fig_frobenius():
    F = pd.read_csv(os.path.join(RES, "per_instance_unit_peak_frobenius.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.35), sharey=True)
    for j, fam in enumerate(("k3", "k4", "k5")):
        ax = axes[j]
        ax.axhline(1.0, color="black", lw=0.6, alpha=0.7, zorder=2)
        for m in (2, 3, 4, 5):
            r = F[(F.group == fam) & (F.order == m)].cat_over_hp_frob.to_numpy()
            sel = m == ORDER[fam]
            md = violin(ax, m, r, m, 10.0 if sel else 2.0, half=0.32, logscale=False)
            ax.text(m, 0.455, f"{md:.2f}", ha="center", va="bottom", fontsize=7.0, color=ink(m, 10.0) if sel else "0.45",
                    family="cmb10" if sel else "cmr10", zorder=6)
        ax.set_xticks((2, 3, 4, 5)); ax.set_xticklabels([f"{m}" for m in (2, 3, 4, 5)])
        ax.tick_params(axis="x", which="both", top=False, bottom=False)
        ax.set_xlim(1.5, 5.5); ax.set_ylim(0.42, 1.8)
        ax.yaxis.set_major_locator(FixedLocator([0.6, 0.8, 1.0, 1.2, 1.4, 1.6]))
        finish(ax); ax.grid(False, axis="x")
        ax.set_xlabel(r"path order $m$", fontsize=8)
        ax.set_title(f"({'abc'[j]})  {FAMLAB[fam]}", fontsize=9)
        if j == 0:
            ax.set_ylabel(r"$\Vert C^{(m)}\Vert_F\,/\,\Vert H_P\Vert_F$", fontsize=8)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(OUT, "fig_supp_frobenius.pdf")); plt.close(fig)
    print("wrote fig_supp_frobenius.pdf")


# --------------------------------------------------------------------------------------------------------------------
# Figure S5: median paired gains as tiles, in the style of Fig. 4 (paper20_fig_lam.py)
# --------------------------------------------------------------------------------------------------------------------
def fig_table_tiles():
    """Main observables only (P_0.95 and P(delta<=2)); the thresholds 0.90 and 0.98 are in Fig. S2."""
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Rectangle
    TINT = 0.06
    ramp = lambda m, t: tuple(1 - (TINT + (1 - TINT) * t) * (1 - np.array(to_rgb(OC[m]))))

    def ink(rgb):
        return "white" if float(np.array(rgb) @ np.array([0.299, 0.587, 0.114])) < 0.5 else "#1a1a1a"

    COLS = [("vanilla", "p95"), ("vanilla", "d2"), ("problem", "p95"), ("problem", "d2")]
    XPOS = np.array([0, 1, 2.25, 3.25])                                  # gap between the two baselines
    S = {(fam, base, obs, T): stats(*paired(fam, f"m{ORDER[fam]}", base, obs, T))
         for fam in FAMS for base, obs in COLS for T in TIMES}
    vmax = np.log1p(max(v["med"] for v in S.values()))
    fig = plt.figure(figsize=(7.4, 5.0))
    gs = GridSpec(2, 2, left=0.075, right=0.99, top=0.91, bottom=0.06, hspace=0.36, wspace=0.14)
    for i, fam in enumerate(FAMS):
        m = ORDER[fam]
        ax = fig.add_subplot(gs[i // 2, i % 2])
        for c, (base, obs) in enumerate(COLS):
            for r, T in enumerate(TIMES):
                v = S[(fam, base, obs, T)]
                col = ramp(m, max(0.0, np.log1p(v["med"])) / vmax)
                x = XPOS[c]
                ax.add_patch(Rectangle((x - 0.5, r - 0.5), 1, 1, facecolor=col, edgecolor="black", lw=0.45, zorder=1, clip_on=False))
                ax.text(x, r + 0.12, f"{100 * v['med']:+.0f}%", ha="center", va="center", fontsize=9, color=ink(col), zorder=4)
                ax.text(x, r - 0.25, f"{100 * v['imp']:.0f}%", ha="center", va="center", fontsize=7, color=ink(col), zorder=4)
        ax.set_xlim(-0.5, XPOS[-1] + 0.5); ax.set_ylim(-0.5, len(TIMES) - 0.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, pad=3, labelsize=8, top=False, right=False, labeltop=True, labelbottom=False)
        ax.set_xticks(XPOS); ax.set_xticklabels([OBSLAB[o] for _, o in COLS])
        ax.set_yticks(range(len(TIMES))); ax.set_yticklabels([f"{T:g}" for T in TIMES])
        ax.set_ylabel(r"$T$", fontsize=8, labelpad=3)
        ax.tick_params(axis="y", labelsize=7)
        for xc, lab in ((0.5, "baseline: uncatalyzed"), (2.75, r"baseline: $C=H_P$")):
            ax.text(xc, -0.62, lab, ha="center", va="top", fontsize=8, color="black")
        ax.set_title(f"({'abcd'[i]})  {FAMLAB[fam]}, order {m}", fontsize=9, pad=16)
    fig.savefig(os.path.join(OUT, "fig_supp_gain_tiles.pdf")); plt.close(fig)
    print("wrote fig_supp_gain_tiles.pdf")


# --------------------------------------------------------------------------------------------------------------------
# LaTeX table (not in the manuscript): Tables S1 and S2 of the first revision in one, plus the complete graph
# --------------------------------------------------------------------------------------------------------------------
def table():
    cols = [("vanilla", o) for o in OBS] + [("problem", "p95"), ("problem", "d2")]
    lines = [r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\hline",
             r" & & \multicolumn{4}{c}{uncatalyzed baseline} & \multicolumn{2}{c}{$C=H_P$ baseline} \\",
             r"Family & $T$ & $P_{0.90}$ & $P_{0.95}$ & $P_{0.98}$ & $P(\delta\le2)$ & $P_{0.95}$ & $P(\delta\le2)$ \\", r"\hline"]
    for fam in FAMS:
        for k, T in enumerate(TIMES):
            row = [f"{FAMLAB[fam]} ($m={ORDER[fam]}$)" if k == 0 else "", f"{T:g}"]
            for base, obs in cols:
                s = stats(*paired(fam, f"m{ORDER[fam]}", base, obs, T))
                row.append(f"${100 * s['med']:+.0f}\\%$ ({100 * s['imp']:.0f}\\%)")
            lines.append(" & ".join(row) + r" \\")
        if fam == "k5":
            lines.append(r"\hline")
    lines += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(OUT, "table_supp_paired_gains.tex"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote table_supp_paired_gains.tex")


fig_scatter()
fig_distributions()
fig_sk_orders()
fig_frobenius()
fig_table_tiles()
table()
