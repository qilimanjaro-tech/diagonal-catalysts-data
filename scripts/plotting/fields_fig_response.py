"""Fig. R1 of the response to the referees (Referee I, point 2: local fields), in the style of the manuscript.
Pulse H(s) = -(1-s) sum X + s H_P + s(1-s) C at 20 spins, H_P = sum_i h_i z_i + sum_{i<j} J_ij z_i z_j with h_i uniform in [-A, A], max|J| = 1.
Bars: mean over the 20 frozen instances of the probability of ending within 5% of the optimum energy of H_P; error bars: standard error.
Arms: no catalyst, reinforced baseline C = H_P, field-aware (sparse) catalyst at order 2 and, on 3-regular graphs, order 4.
At A = 0 the field-aware catalyst is the catalyst of the paper. Order colours of the manuscript.
Inputs: data/results_fields_dyn20_T2/k3_all_arms_all_T.csv and sk_all_arms_all_T.csv (scripts/simulation/fields_join_all_T.py). No simulation is run here.

    python3 scripts/plotting/fields_fig_response.py [data dir] [output pdf]
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
DAT = sys.argv[1] if len(sys.argv) > 1 else "data/results_fields_dyn20_T2"; OUTF = sys.argv[2] if len(sys.argv) > 2 else "response_fig_local_fields.pdf"
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 9, "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": False, "ytick.right": True, "xtick.labelsize": 8, "ytick.labelsize": 8})
AS = (0.0, 0.1, 1.0, 10.0); TS = (6, 14)
STY = {"hp": dict(color="0.25"), "rf": dict(color="0.72"), "m2": dict(color="#0072B2"), "m4": dict(color="#E69F00")}
LAB = {"hp": "no catalyst", "rf": r"reinforced, $C=H_P$", "m2": "catalyst, order 2", "m4": "catalyst, order 4"}
FAM = {"k3": ("3-regular", ("hp", "rf", "m2", "m4"), {"hp": ("vanilla", "vanilla"), "rf": ("reinforced", "reinforced"), "m2": ("paper2", "sparse2"), "m4": ("paper4", "sparse4")}),
       "sk": ("complete", ("hp", "rf", "m2"), {"hp": ("vanilla", "vanilla"), "rf": ("reinforced", "reinforced"), "m2": ("paper", "sparse")})}
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.5)); k = 0
for r, fam in enumerate(("k3", "sk")):
    name, arms, src = FAM[fam]; X = pd.read_csv(os.path.join(DAT, f"{fam}_all_arms_all_T.csv")); wd = 0.8 / 4
    for c, T in enumerate(TS):
        a = ax[r, c]; a.grid(True, axis="y", color="0.87", lw=0.5); a.set_axisbelow(True)
        for i, A in enumerate(AS):
            for j, arm in enumerate(arms):
                v = X[(X["T"] == T) & np.isclose(X.A, A) & (X.arm == src[arm][0 if A == 0 else 1])].P095.to_numpy(); assert len(v) == 20, (fam, T, A, arm, len(v))
                a.bar(i + wd * (j - (len(arms) - 1) / 2), v.mean(), wd * 0.9, yerr=v.std(ddof=1) / np.sqrt(len(v)), error_kw=dict(ecolor="black", lw=0.7, capsize=1.5), zorder=3, **STY[arm])
                print(fam, T, A, arm, round(v.mean(), 3))
        a.set_xticks(range(4)); a.set_xticklabels([r"$A=0$", r"$0.1$", r"$1$", r"$10$"]); a.set_ylim(0, 0.45 if T == 6 else 0.85)
        a.set_title(f"({'abcd'[k]})  {name}, $T={T}$", fontsize=9.5); k += 1
        if c == 0: a.set_ylabel(r"$P(E/E_{\mathrm{GS}}\geq0.95)$", fontsize=9.5)
        if r == 1: a.set_xlabel("field amplitude", fontsize=9.5)
fig.legend(handles=[Patch(label=LAB[q], **STY[q]) for q in ("hp", "rf", "m2", "m4")], loc="upper center", ncol=4, frameon=False, fontsize=8.5, handlelength=1.4, columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.2, h_pad=0.9); fig.savefig(OUTF); print("wrote", OUTF)
