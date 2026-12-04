"""Figure: statics of H_P + C^(m) on 3-regular graphs, top row n = 20 (the instances of the dynamics), bottom row n = 1024.
Left: shell separation xi_d of H_P + C^(m) relative to that of H_P, shell by shell, about the ground state (n = 20) or the best state
found (n = 1024). Right: Hamming distance, per spin, from that state to the ground state of H_P + lam*C^(m) (n = 20, exact, solid)
and to the local minimum reached from it by single-spin descent (dashed; the only one available at n = 1024), against lam.
Inputs: paper20_statics_fig_k3.npz (paper20_statics_fig.py), ref_profile_k3.npz and manifold_relax.csv (manifold_relax.py).

    python3 scripts/plotting/paper20_fig_statics.py [dir with the three inputs] [output pdf]
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
SRC = sys.argv[1] if len(sys.argv) > 1 else "."; OUTF = sys.argv[2] if len(sys.argv) > 2 else "fig_statics.pdf"
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True})
OC = {2: "#0072B2", 3: "#009E73", 4: "#E69F00", 5: "#D55E00"}; rng = np.random.default_rng(0)


def band(ax, x, D, col, ls="-", label=None, marker=None, markevery=None, spread=False):
    """Mean over instances (rows of D). Band: 95% bootstrap interval of the mean, or (spread) the 10th-90th percentile of the instances."""
    bs = D if spread else D[rng.integers(0, len(D), (4000, len(D)))].mean(1); lo, hi = (10, 90) if spread else (2.5, 97.5)
    ax.fill_between(x, np.percentile(bs, lo, 0), np.percentile(bs, hi, 0), color=col, alpha=0.12 if spread else 0.18, lw=0)
    ax.plot(x, D.mean(0), color=col, lw=1.4, ls=ls, label=label, marker=marker, ms=3.2, mfc="white", mew=0.9, markevery=markevery)


S = np.load(os.path.join(SRC, "paper20_statics_fig_k3.npz")); P = np.load(os.path.join(SRC, "ref_profile_k3.npz")); R = pd.read_csv(os.path.join(SRC, "manifold_relax.csv")); R = R[R.k == 3]
orders = [int(m) for m in S["orders"]]; lam20 = S["lams"]; lamL = np.array(sorted(R.lam.unique())); nL = 2 * (len(P["d"]) + 1)
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.9)); ME = slice(1, None, 2)          # markers at lam = 0.1, 0.2, ..., 1
for mi, m in enumerate(orders):
    band(ax[0, 0], np.arange(1, 10) / 20, S["xi"][:, mi + 1, 1:] / S["xi"][:, 0, 1:], OC[m], label=rf"$m={m}$", marker="o", spread=True)
    band(ax[0, 1], lam20, S["dist"][:, mi] / 20, OC[m], marker="o", markevery=ME); band(ax[0, 1], lam20, S["relax"][:, mi] / 20, OC[m], ls="--", marker="o", markevery=ME)
    band(ax[1, 0], P["d"] / nL, P["G"][:, mi].astype(float), OC[m], marker="o", markevery=[int(np.argmin(np.abs(P["d"] / nL - v))) for v in np.arange(1, 10) / 20], spread=True)
    band(ax[1, 1], lamL, R[R.m == m].pivot(index="idx", columns="lam", values="dist")[list(lamL)].values / nL, OC[m], ls="--", marker="o", markevery=ME)
for a in ax[:, 0]:
    a.axhline(1, color="black", lw=0.6, alpha=0.7); a.set_xlim(0, 0.5); a.set_ylim(0.7, 2.15); a.set_ylabel(r"$\xi_d(H_P+C^{(m)})\,/\,\xi_d(H_P)$", fontsize=9)
for a in ax[:, 1]:
    a.set_xlim(0, 1.0); a.set_xticks([0, 0.25, 0.5, 0.75, 1]); a.set_ylim(0, None); a.set_ylabel(r"displacement per spin", fontsize=8)
for a in ax[:, 0]: a.set_xlabel(r"$d/n$", fontsize=9)
for a in ax[:, 1]: a.set_xlabel(r"$\lambda$", fontsize=9)
for a, t, nn in zip(ax.ravel(), "abcd", (20, 20, nL, nL)):
    a.grid(alpha=0.3, lw=0.4); a.tick_params(labelsize=7, length=2.5); a.set_title(rf"({t})  $n={nn}$", fontsize=9)
ax[0, 0].legend(fontsize=7, frameon=False, loc="upper left")
ax[0, 1].plot([], [], color="0.3", lw=1.3, marker="o", ms=3.2, mfc="white", mew=0.9, label="ground state"); ax[0, 1].plot([], [], color="0.3", lw=1.3, ls="--", marker="o", ms=3.2, mfc="white", mew=0.9, label="descent"); ax[0, 1].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout(w_pad=1.6, h_pad=1.0); fig.savefig(OUTF); print("wrote", OUTF)
