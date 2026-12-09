"""Fig. 5 of the manuscript: spectrum and populations along the fixed-strength ramp at equal norm (3-regular, n = 20).
Median over the instances, bands = quartiles. (a) gap E1 - E0, (b) transition matrix element |<1|dH/ds|0>|,
(c) adiabatic sensitivity |<1|dH/ds|0>| / (E1 - E0)^2, (d) population of the instantaneous ground state during a ramp of duration T.
Black dashed: ramp to H_P. Colours: ramp to H_P + C^(m) at strength 1 (order colours of the manuscript).
Inputs: data/results_spectra20/spectra20_profiles.npz (scripts/simulation/spectra20_summary.py).

    python3 scripts/plotting/spectra20_fig_paper.py [results dir] [output pdf] [T]     # T = 10 in the manuscript
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
RES = sys.argv[1] if len(sys.argv) > 1 else "data/results_spectra20"; OUTF = sys.argv[2] if len(sys.argv) > 2 else "fig_spectrum_ramp_3reg_n20.pdf"; T = int(sys.argv[3]) if len(sys.argv) > 3 else 10
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 9, "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "xtick.labelsize": 8, "ytick.labelsize": 8})
z = np.load(os.path.join(RES, "spectra20_profiles.npz")); G = z["grid"]; arms = [str(a) for a in z["arms"]]
COL = {"HP": "black", "m2": "#0072B2", "m3": "#009E73", "m4": "#E69F00", "m5": "#D55E00"}; LAB = {"HP": r"$H_P$", **{f"m{m}": f"order {m}" for m in (2, 3, 4, 5)}}
Y = {"gap": z["gap"], "coup": z["sens"] * z["gap"] ** 2, "sens": z["sens"], "pop": z[f"pop0_T{T}"]}
Q = [("gap", "gap", r"$\Delta=E_1-E_0$"), ("coup", "matrix element", r"$|\langle 1|\partial_sH|0\rangle|$"), ("sens", "adiabatic sensitivity", r"$|\langle 1|\partial_sH|0\rangle|\,/\,\Delta^2$"), ("pop", rf"ground-state population, $T={T}$", r"$|\langle 0(s)|\psi(s)\rangle|^2$")]
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.9))
for k, (q, title, yl) in enumerate(Q):
    a = ax.flat[k]; a.grid(True, color="0.87", lw=0.5); a.set_axisbelow(True)
    for arm in arms:
        y = Y[q][arms.index(arm)]; c = COL[arm]
        a.fill_between(G, np.percentile(y, 25, 0), np.percentile(y, 75, 0), color=c, alpha=0.16, lw=0)
        if arm == "HP": a.plot(G, np.median(y, 0), color=c, lw=1.6, ls="--", marker="o", ms=3.6, mfc="white", mec=c, mew=0.9, markevery=3, label=LAB[arm])
        else: a.plot(G, np.median(y, 0), color=c, lw=1.8, marker="o", ms=3.8, mfc=c, mec="white", mew=0.6, markevery=3, label=LAB[arm])
    a.set_title(f"({'abcd'[k]})", fontsize=9.5); a.set_xlabel(r"$s$", fontsize=10); a.set_ylabel(yl, fontsize=10); a.set_xlim(0, 1)
    if q == "gap": a.set_ylim(0, 2.0)
    if q == "coup": a.set_ylim(0, None)
    if q == "sens": a.set_yscale("log"); a.set_ylim(0.03, 60)
    if q == "pop": a.set_ylim(0, 1.03)
ax[0, 0].legend(frameon=False, fontsize=8, loc="upper right", handlelength=2.4, borderaxespad=0.5)
fig.tight_layout(w_pad=1.2, h_pad=0.9); fig.savefig(OUTF); print("wrote", OUTF)
