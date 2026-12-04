"""Summary of paper20_ramp.py and of the pulse runs by order: statics of H_P + C^(m) on the paper's 20-spin instances,
ramp to H_P + C^(m) scored on its own optimum, and the pulse gain by order (paper20_dyn.py, scheme s2_0.1).

    python3 scripts/simulation/paper20_ramp_summary.py
"""
import os, glob, json
import numpy as np, pandas as pd
OUT = "data/results_n20"; ORDER = {"k3": 4, "k4": 3, "k5": 2}
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
dyn = []; sta = []
for f in sorted(glob.glob(os.path.join(OUT, "ramp_parts", "*.json"))):
    r = json.load(open(f)); dyn += r["dyn"]; sta += r["sta"]
D = pd.DataFrame(dyn); S = pd.DataFrame(sta)
ov = np.array(S.pop("ov").tolist()); S["inner"] = ov[:, :4].mean(1); S["outer"] = ov[:, 8:].mean(1); S["all"] = ov.mean(1)
for d in range(10): S[f"ov{d}"] = ov[:, d]
D.to_csv(os.path.join(OUT, "paper20_ramp_runs.csv"), index=False); S.to_csv(os.path.join(OUT, "paper20_statics.csv"), index=False)
print("instances per family:", D.groupby("fam").idx.nunique().to_dict())

def boot(x, B=2000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

print("\n(A) statics, means over instances. inner = shell pairs d = 0..3, outer = d = 8, 9; H_P row is m = 0")
base = S[S.m == 0].set_index(["fam", "idx"]); rows = []
for (fam, m, ref), g in S[S.m > 0].groupby(["fam", "m", "ref"]):
    b = base.loc[list(zip(g.fam, g.idx))]
    rows.append(dict(fam=fam, m=m, ref=ref, n=len(g), HP_inner=b.inner.mean(), inner=g.inner.mean(), HP_outer=b.outer.mean(), outer=g.outer.mean(), HP_all=b["all"].mean(), all=g["all"].mean(),
                     displaced=g.displaced.mean(), dist_if_displaced=g[g.displaced].dist.mean(), penalty_if_displaced=g[g.displaced].penalty.mean(),
                     gamma=g.gamma.mean(), gamma_pos=(g.gamma > 0).mean(), SC_over_SJ=g.SC_over_SJ.mean(), couplers_per_spin=2 * g.couplers.mean() / 20))
A = pd.DataFrame(rows); A.to_csv(os.path.join(OUT, "paper20_statics_means.csv"), index=False); print(A.round(3).to_string(index=False))

print("\n(B) ramp to H_P + C^(m): probability of the optimum of the endpoint (pgs_end) and of ending within 5% of it (p95_end), means;\n    bare = ramp to H_P, matched = ramp to c*H_P with the coupling norm of H_P + C")
W = D.pivot_table(index=["fam", "idx", "m", "T"], columns="arm", values=["pgs_end", "p95_end", "pgs", "p95"]).reset_index()
bare = D[D.arm == "bare"].set_index(["fam", "idx", "T"]); rows = []
for (fam, m, T), g in D[D.m > 0].groupby(["fam", "m", "T"]):
    c = g[g.arm == "cat"].set_index("idx"); k = g[g.arm == "matched"].set_index("idx").loc[c.index]; b = bare.loc[[(fam, i, T) for i in c.index]]
    r = dict(fam=fam, m=m, T=T, n=len(c))
    for q in ("pgs_end", "p95_end"):
        diff = c[q].values - k[q].values; lo, hi = boot(diff)
        r.update({f"{q}_bare": b[q].mean(), f"{q}_matched": k[q].mean(), f"{q}_cat": c[q].mean(), f"{q}_gain": diff.mean(), f"{q}_gain_lo": lo, f"{q}_gain_hi": hi, f"{q}_share": (diff > 0).mean()})
    r.update(pgs_HP_cat=c.pgs.mean(), pgs_HP_bare=b.pgs.mean(), scale=k.scale.mean())
    rows.append(r)
B = pd.DataFrame(rows); B.to_csv(os.path.join(OUT, "paper20_ramp_means.csv"), index=False)
print(B[["fam", "m", "T", "n", "scale", "pgs_end_bare", "pgs_end_matched", "pgs_end_cat", "pgs_end_gain", "pgs_end_gain_lo", "pgs_end_gain_hi", "pgs_end_share", "p95_end_matched", "p95_end_cat", "p95_end_gain", "pgs_HP_bare", "pgs_HP_cat"]].round(3).to_string(index=False))

print("\n(C) within instances: Spearman correlation between the reduction of the mean shell overlap about the endpoint optimum (H_P minus H_P + C, same band)\n    and the gain of the ramp over the matched ramp, pooled over orders")
st = S[(S.m > 0) & (S.ref == "end")].set_index(["fam", "idx", "m"]); rows = []
for (fam, T), g in D[D.m > 0].groupby(["fam", "T"]):
    c = g[g.arm == "cat"].set_index(["fam", "idx", "m"]); k = g[g.arm == "matched"].set_index(["fam", "idx", "m"]).loc[c.index]
    gain = (c.pgs_end - k.pgs_end); s = st.loc[c.index]; b = base.loc[[(f, i) for f, i, _ in c.index]]
    r = dict(fam=fam, T=T, n=len(c))
    for band in ("inner", "outer", "all"):
        red = b[band].values - s[band].values; r[f"rho_{band}"] = pd.Series(red).corr(pd.Series(gain.values), method="spearman")
    rows.append(r)
C = pd.DataFrame(rows); C.to_csv(os.path.join(OUT, "paper20_ramp_corr.csv"), index=False); print(C.round(2).to_string(index=False))

print("\n(D) pulse (scheme s2_0.1), by order: median P(rho >= 0.95), median relative gain over vanilla and over C = H_P, share improved")
p = os.path.join(OUT, "paper20_runs.csv")
if os.path.exists(p):
    R = pd.read_csv(p); R = R[R.scheme == "s2_0.1"]; rows = []
    for (fam, T), g in R.groupby(["fam", "T"]):
        w = g.pivot(index="idx", columns="arm", values="p95"); wg = g.pivot(index="idx", columns="arm", values="pgs")
        for arm in ("m2", "m3", "m4", "m5", "problem"):
            if arm not in w: continue
            w = w.dropna(subset=[arm]); rv = (w[arm] - w.vanilla) / w.vanilla; rp = (w[arm] - w.problem) / w.problem
            rows.append(dict(fam=fam, T=T, arm=arm, n=len(w), p95_van=w.vanilla.median(), p95=w[arm].median(), rel_vs_vanilla=rv.median(), better_than_vanilla=(rv > 0).mean(),
                             rel_vs_problem=rp.median(), better_than_problem=(rp > 0).mean(), pgs_van=wg.vanilla.median(), pgs=wg[arm].median(), mean_p95=w[arm].mean()))
    P = pd.DataFrame(rows); P.to_csv(os.path.join(OUT, "paper20_pulse_by_order.csv"), index=False); print(P.round(3).to_string(index=False))
    best = P[P.arm != "problem"].loc[P[P.arm != "problem"].groupby(["fam", "T"]).rel_vs_vanilla.idxmax(), ["fam", "T", "arm", "rel_vs_vanilla"]]
    print("\nbest order by median relative gain over vanilla:"); print(best.round(3).to_string(index=False))
