"""Fig. 3 of the manuscript (probability redistribution, 3-regular, n = 20) from the exact runs (paper20_hist.py).

    python3 scripts/plotting/paper20_fig_results.py [results dir] [output pdf]
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
RES = sys.argv[1] if len(sys.argv) > 1 else "data/results_n20"; OUTF = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "fig_results_3reg_combined_n20.pdf")
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
COL = {"m2": "#0072B2", "m3": "#009E73", "m4": "#E69F00", "m5": "#D55E00", "problem": "black"}
LAB = {"m2": "order 2", "m3": "order 3", "m4": "order 4", "m5": "order 5", "problem": r"$C=H_P$"}
XLO = (0.0, 0.4, 0.6); NBIN = 25; B = 5000
z = np.load(os.path.join(RES, "paper20_hist_k3.npz")); H = z["rho_hist"]; D = z["ham"]; arms = [str(a) for a in z["arms"]]; times = z["times"]; iv = arms.index("vanilla")


def boot(M, seed):
    M = np.asarray(M, float); med = np.median(M, 0); rng = np.random.default_rng(seed); idx = rng.integers(0, len(M), (B, len(M)))
    bs = np.stack([np.median(M[idx[b0:b0 + 250]], 1) for b0 in range(0, B, 250)]).reshape(B, -1)
    return med, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)


def eb(ax, x, med, lo, hi, arm, ms=3.0, label=True):
    c = COL[arm]
    ax.errorbar(x, med, yerr=[med - lo, hi - med], marker="o", ms=ms, lw=1.3, ls="--" if arm == "problem" else "-", color=c, mfc="white", mec=c, mew=0.9, capsize=2, elinewidth=0.7,
                label=LAB[arm] if label else None, zorder=3 if arm != "problem" else 4)


fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.3)); ins_top = {1: ([0.24, 0.38, 0.30, 0.56], (0.05, 0.20)), 2: ([0.24, 0.38, 0.30, 0.56], (0.15, 0.34))}
for ti, T in enumerate(times):
    lo = XLO[ti]; w = (1 - lo) / NBIN; f = int(round(w / 0.002)); i0 = 1 + int(round(lo / 0.002)); x = lo + w * (np.arange(NBIN) + 0.5)
    ax = axes[0, ti]; ax.axvspan(0.95, 1.0, color="#009E73", alpha=0.10, lw=0, zorder=0); series = []
    for a, arm in enumerate(arms):
        if arm == "vanilla": continue
        d = (H[:, a, ti, i0:] - H[:, iv, ti, i0:]).reshape(len(H), NBIN, f).sum(-1); med, l, h = boot(d, ti); eb(ax, x, med, l, h, arm); series.append((arm, med, l, h))
    ax.axhline(0, color="black", lw=0.6, alpha=0.7); ax.grid(alpha=0.3, lw=0.4); ax.set_title(rf"$T={T:g}$", fontsize=9); ax.set_xlim(lo, 1.02); ax.set_xlabel(r"$E/E_{\mathrm{GS}}$", fontsize=8)
    if ti in ins_top:
        box, yl = ins_top[ti]; ins = ax.inset_axes(box)
        for arm, med, l, h in series: eb(ins, x[-2:], med[-2:], l[-2:], h[-2:], arm, ms=2.6, label=False)
        top = max(h[-1] for _, _, _, h in series); bot = min(l[-1] for a_, _, l, _ in series if a_ != "problem")
        ins.set_xlim(0.96, 1.0); ins.set_ylim(0.05 * np.floor(0.8 * bot / 0.05), 0.05 * np.ceil(1.02 * top / 0.05)); ins.set_xticks([0.96, 0.98, 1.0]); ins.grid(alpha=0.3, lw=0.4); ins.tick_params(labelsize=5.5, length=2); ax.indicate_inset_zoom(ins, edgecolor="black", alpha=0.4)
    if ti == 0:
        ax.set_ylabel(r"$\Delta P(E)$", fontsize=8); ax.text(0.985, 0.96, "ground\nstate", transform=ax.transAxes, ha="right", va="top", fontsize=5.6, color="0.4", linespacing=0.9)
    ax2 = axes[1, ti]; ax2.axvspan(-0.5, 0.5, color="#009E73", alpha=0.10, lw=0, zorder=0); ins = ax2.inset_axes([0.45, 0.52, 0.5, 0.42]); dx = np.arange(11)
    for a, arm in enumerate(arms):
        if arm == "vanilla": continue
        med, l, h = boot(D[:, a, ti] - D[:, iv, ti], ti); eb(ax2, dx, med, l, h, arm, ms=2.6); eb(ins, dx[:3], med[:3], l[:3], h[:3], arm, ms=2.6, label=False)
    ins.axhline(0, color="black", lw=0.6, alpha=0.7); ins.set_xticks([0, 1, 2]); ins.set_xlim(-0.3, 2.3); ins.grid(alpha=0.3, lw=0.4); ins.tick_params(labelsize=5.5, length=2)
    ax2.indicate_inset_zoom(ins, edgecolor="black", alpha=0.4); ax2.axhline(0, color="black", lw=0.6, alpha=0.7); ax2.grid(alpha=0.3, lw=0.4); ax2.set_xlim(-0.5, 10.5); ax2.set_xlabel(r"$\delta$", fontsize=8)
    if ti == 0: ax2.set_ylabel(r"$\Delta P(\delta)$", fontsize=8)
for row in (0, 1):
    ymin = min(a.get_ylim()[0] for a in axes[row]); ymax = max(a.get_ylim()[1] for a in axes[row])
    for a in axes[row]: a.set_ylim(ymin, ymax); a.tick_params(labelsize=7, length=2.5)
axes[0, 0].legend(fontsize=7, loc="upper left", ncol=2, frameon=False, columnspacing=1.0, handlelength=1.8)
fig.tight_layout(); fig.savefig(OUTF); print("wrote", OUTF, len(H), "instances")
