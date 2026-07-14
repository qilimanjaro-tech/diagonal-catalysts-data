#!/usr/bin/env python
"""Single-column layout of the paper's Figure 4 static-landscape diagnostics.

The four panels are stacked vertically to fit one journal column. The script
reads the bundled cached curves in ``data/static_landscape/`` and therefore
never recomputes the underlying statistics -- pure restyle. Panels:
  (a) relative within-shell spread sigma[H|d]/|H(z*)|
  (b) shell mean <H>_d (the funnel parabola, with legend)
  (c) adjacent-shell band overlap
  (d) within-shell Pearson correlation r_d(H_P+C, H_P)
Run: python plot_static_landscape.py
"""
import sys

from paths import DATA_DIR, FIGURES_DIR, configure_runtime

configure_runtime()

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import prl_style
prl_style.apply_prl_style()

CACHE = DATA_DIR / "static_landscape" / "fig_combined3_3reg_n20.npz"
ORDERS = [2, 3, 4, 5]
KEYS = ["HP"] + ORDERS
COL = prl_style.ORDER_COLORS
n = 20
dvals = np.arange(n + 1)
half = n // 2
dd = np.arange(n)


def main():
    if not CACHE.exists():
        sys.exit(f"missing bundled cache: {CACHE}")
    avg = dict(np.load(CACHE))
    rel = {k: avg[f"rel_{k}"] for k in KEYS}
    mean_ = {k: avg[f"mean_{k}"] for k in KEYS}
    ov = {k: avg[f"ov_{k}"] for k in KEYS}
    corr = {k: avg[f"corr_{k}"] for k in KEYS}

    fig, ax = plt.subplots(4, 1, figsize=(3.5, 9.0))

    def draw(a, data, xs):
        for k in ORDERS:
            a.plot(xs, data[k][:len(xs)], "-o", color=COL[k], lw=1.3, ms=3.0, mfc="white",
                   mew=0.9, label=f"order {k}")
        a.plot(xs, data["HP"][:len(xs)], "--o", color=prl_style.BASELINE_COLOR, lw=1.3,
               ms=3.0, mfc="white", mew=0.9, label=r"$H_P$")
        a.grid(alpha=0.3)

    LBL, TTL, XLB = 9, 10, 8.5

    # (a) relative within-shell spread
    draw(ax[0], rel, dvals)
    ax[0].set_ylabel(r"$\sigma[H\mid d]\,/\,|H(z^\star)|$", fontsize=LBL)
    ax[0].set_title("(a)", fontsize=TTL)
    ax[0].set_xlabel(r"$d_H$", fontsize=XLB)

    # (b) shell-mean parabola (legend in the empty lower-center of the funnel)
    draw(ax[1], mean_, dvals)
    ax[1].axhline(0, color="gray", lw=0.6, ls=":")
    ax[1].set_ylabel(r"$\mathbb{E}[H(z)\mid d]$", fontsize=LBL)
    ax[1].set_title("(b)", fontsize=TTL)
    ax[1].set_xlabel(r"$d_H$", fontsize=XLB)
    ax[1].legend(fontsize=7.5, ncol=2, loc="lower center")
    ymin = float(mean_[5][0])
    ax[1].text(0.4, ymin, r"$z^\star$", fontsize=8, color="0.35", ha="left", va="bottom")
    ax[1].text(n - 0.4, ymin, r"$-z^\star$", fontsize=8, color="0.35", ha="right", va="bottom")

    # (c) adjacent-shell band overlap
    draw(ax[2], {k: ov[k] for k in KEYS}, dd[:half])
    ax[2].set_ylabel(r"$\mathrm{max}\!\left(0,\,1-\frac{\langle H\rangle_{d+1}-\langle H\rangle_d}"
                     r"{\sigma_d+\sigma_{d+1}}\right)$", fontsize=8.5)
    ax[2].set_title("(c)", fontsize=TTL)
    ax[2].set_xlabel(r"shell pair $(d_H,d_H{+}1)$", fontsize=XLB)

    # (d) within-shell Pearson correlation
    draw(ax[3], corr, dvals)
    ax[3].set_ylabel(r"$r_d\!\left(H_P+C,\,H_P\right)$", fontsize=LBL)
    ax[3].set_title("(d)", fontsize=TTL)
    ax[3].set_xlabel(r"$d_H$", fontsize=XLB)

    for a in ax:
        a.tick_params(labelsize=7.5)
    fig.tight_layout(h_pad=1.2)
    out_pdf = FIGURES_DIR / "fig_combined3_3reg_n20_colV2.pdf"
    out_png = FIGURES_DIR / "fig_combined3_3reg_n20_colV2.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=200)
    print(f"wrote {out_pdf}\nwrote {out_png}  (nI={int(avg['nI'])})")


if __name__ == "__main__":
    main()
