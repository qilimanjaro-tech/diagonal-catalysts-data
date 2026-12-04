"""Summary and figure of paper20_lam.py: ramp to H_P + lam*C^(m) at fixed norm, 3-regular, by strength, sweep time and order.

    python3 scripts/plotting/paper20_lam_summary.py [results dir] [figure pdf] [abs]     # paper20_lam_runs.csv, paper20_lam_statics.csv, paper20_lam_means.csv, fig_lam_heatmap.pdf
"""
import os, sys, glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
RES = sys.argv[1] if len(sys.argv) > 1 else "data/results_n20"; OUTF = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "fig_lam_heatmap.pdf"); FAM = "k3"
ABS = len(sys.argv) > 3 and sys.argv[3] == "abs"          # colours: absolute probability (a, b share a scale) instead of relative to the row maximum
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
if os.path.isdir(os.path.join(RES, "lam_parts")):
    dyn = []; sta = []
    for f in sorted(glob.glob(os.path.join(RES, "lam_parts", "*.json"))):
        r = json.load(open(f)); dyn += r["dyn"]; sta += r["sta"]
    D = pd.DataFrame(dyn); S = pd.DataFrame(sta); ov = np.array(S.pop("ov").tolist()); S["inner"] = ov[:, :4].mean(1); S["outer"] = ov[:, 8:].mean(1); S["all"] = ov.mean(1)
    for d in range(10): S[f"ov{d}"] = ov[:, d]
    D.to_csv(os.path.join(RES, "paper20_lam_runs.csv"), index=False); S.to_csv(os.path.join(RES, "paper20_lam_statics.csv"), index=False)
else:
    D = pd.read_csv(os.path.join(RES, "paper20_lam_runs.csv")); S = pd.read_csv(os.path.join(RES, "paper20_lam_statics.csv"))
D = D[D.fam == FAM]; S = S[S.fam == FAM]
full = D.groupby("idx").m.nunique(); keep = full[full == 5].index; D = D[D.idx.isin(keep)]; S = S[S.idx.isin(keep)]          # instances with every order done
print("instances with all orders:", len(keep))
bare = D[D.m == 0]; rows = []
for (m, lam, T), g in D[D.m > 0].groupby(["m", "lam", "T"]):
    b = bare[bare["T"] == T].set_index("idx").loc[g.idx]; r = dict(m=m, lam=lam, T=T, n=len(g))
    for q in ("pgs_end", "p95_end", "pgs", "p95"):
        r[q] = g[q].mean(); r[q + "_bare"] = b[q].mean(); r[q + "_share"] = float((g[q].values > b[q].values).mean())
    rows.append(r)
M = pd.DataFrame(rows); M.to_csv(os.path.join(RES, "paper20_lam_means.csv"), index=False)
st = S[(S.m > 0) & (S.ref == "end")].groupby(["m", "lam"]).agg(displaced=("displaced", "mean"), dist=("dist", "mean"), penalty=("penalty", "mean"), ov_own=("all", "mean")).reset_index()
sh = S[(S.m > 0) & (S.ref == "HP")].groupby(["m", "lam"]).agg(ov_HP=("all", "mean"), ov_HP_inner=("inner", "mean"), ov_HP_outer=("outer", "mean")).reset_index()
st = st.merge(sh, on=["m", "lam"]); st.to_csv(os.path.join(RES, "paper20_lam_statics_means.csv"), index=False)
print("bare (lam = 0): overlap", round(float(S[S.m == 0]["all"].mean()), 4), "| means by T:"); print(bare.groupby("T")[["pgs", "p95"]].mean().round(4).to_string())
print("\nstatics, means over instances"); print(st.round(3).to_string(index=False))
for q, name in (("pgs_end", "P(own optimum)"), ("pgs", "P(optimum of H_P)"), ("p95", "P(E_P/E_0 >= 0.95)"), ("p95_end", "P(within 5% of own optimum)")):
    print(f"\n{name}: mean  [share of instances above the bare ramp]")
    t = M.pivot_table(index=["m", "T"], columns="lam", values=q); t.insert(0, 0.0, [float(bare[bare["T"] == T][q].mean()) for _, T in t.index]); print(t.round(3).to_string())
    print(M.pivot_table(index=["m", "T"], columns="lam", values=q + "_share").round(2).to_string())

# ---- figure: rows = quantity, columns = order; tiles T x lam
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8, "axes.linewidth": 0.6})
lams = [0.0] + sorted(M.lam.unique()); labs = ["0", ".125", ".25", ".5", ".75", "1", r"$\infty$"][:len(lams)]; Ts = sorted(M["T"].unique()); orders = sorted(M.m.unique())
QS = (("pgs_end", "(a)"), ("pgs", "(b)"), ("p95", "(c)"))          # (a) own optimum, (b) optimum of H_P, (c) E_P/E_GS >= 0.95; described in the caption
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
ORDER_COLORS = {2: "#0072B2", 3: "#009E73", 4: "#E69F00", 5: "#D55E00"}          # the order colours of the other figures
CMAP = {m: LinearSegmentedColormap.from_list(f"order{m}", ["white", c]) for m, c in ORDER_COLORS.items()}
VMAX = {}; ims = {}
fig = plt.figure(figsize=(7.4, 4.1)); gs = GridSpec(len(QS), len(orders), left=0.085, right=0.985, top=0.93, bottom=0.10, hspace=0.16, wspace=0.07)
for i, (q, title) in enumerate(QS):
    Z = {m: np.array([[float(bare[bare["T"] == T][q].mean()) if l == 0 else float(M[(M.m == m) & (M.lam == l) & (M["T"] == T)][q].iloc[0]) for l in lams] for T in Ts]) for m in orders}
    rowmax = np.max([z.max(1) for z in Z.values()], 0)                      # per sweep time, over orders and strengths
    if ABS: rowmax = np.full(len(Ts), VMAX.setdefault("ab" if i < 2 else "c", max(float(M[qq].max()) for qq in (("pgs_end", "pgs") if i < 2 else ("p95",)))))
    for j, m in enumerate(orders):
        ax = fig.add_subplot(gs[i, j]); rel = Z[m] / rowmax[:, None]; im = ax.imshow(rel, origin="lower", aspect="auto", cmap=CMAP[int(m)], vmin=0, vmax=1); ims[i] = im
        for y in range(len(Ts)):
            x = int(np.argmax(Z[m][y])); ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, ec="black", lw=1.0, zorder=3))
            for x2 in range(len(lams)):
                v = 100 * Z[m][y, x2]; ax.text(x2, y, f"{v:.0f}" if v >= 9.95 else (f"{v:.1f}" if v >= 0.995 else f"{v:.2f}"), ha="center", va="center", fontsize=5.0, color="white" if (np.array(CMAP[int(m)](rel[y, x2])[:3]) @ np.array([0.299, 0.587, 0.114])) < 0.5 else "black")
        ax.set_xticks(range(len(lams))); ax.set_xticklabels(labs if i == len(QS) - 1 else [], fontsize=6); ax.set_yticks(range(len(Ts))); ax.set_yticklabels([f"{T:g}" for T in Ts] if j == 0 else [], fontsize=6.5)
        ax.tick_params(length=2); ax.axvline(0.5, color="0.35", lw=0.6); ax.axvline(len(lams) - 1.5, color="0.35", lw=0.6)
        if i == 0: ax.set_title(rf"$m={m}$", fontsize=9)
        if j == 0: ax.set_ylabel(r"$T$", fontsize=8, labelpad=2); ax.text(-0.30, 0.5, title, transform=ax.transAxes, fontsize=9, ha="right", va="center")
        if i == len(QS) - 1: ax.set_xlabel(r"$\lambda$", fontsize=9)
fig.savefig(OUTF); print("\nwrote", OUTF)
