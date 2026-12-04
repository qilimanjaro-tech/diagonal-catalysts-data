"""Numerical summary of paper20_lam.py (the figure, Fig. 4, is drawn by paper20_fig_lam.py): ramp to H_P + lam*C^(m) at fixed norm, 3-regular, by strength, sweep time and order.

    python3 scripts/plotting/paper20_lam_summary.py [results dir]     # prints the numbers quoted in the text; writes paper20_lam_means.csv, paper20_lam_statics_means.csv
"""
import os, sys, glob, json
import numpy as np, pandas as pd
RES = sys.argv[1] if len(sys.argv) > 1 else "data/results_n20"; FAM = "k3"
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
