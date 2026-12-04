"""Summary of paper20_dyn.py: (1) the 'paper' scheme against the paper's 10,000-shot values (same histogram rule),
(2) time-step convergence of the second-order scheme, (3) the headline numbers under each scheme.

    python3 scripts/simulation/paper20_dyn_summary.py
"""
import os, glob
import numpy as np, pandas as pd
DIR = "data/instances_n20"; OUT = "data/results_n20"
ORDER = {"k3": 4, "k4": 3, "k5": 2}
pd.set_option("display.width", 250)

R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, "parts", "*.csv")))], ignore_index=True)
R = R.drop_duplicates(["fam", "idx", "T", "arm", "scheme"]).reset_index(drop=True)
R.to_csv(os.path.join(OUT, "paper20_runs.csv"), index=False)
print("runs:", len(R), "| instances per family and scheme:"); print(R.groupby(["scheme", "fam"]).idx.nunique().unstack().to_string())
print("worst |norm - 1|:", float((R.norm - 1).abs().max()))

# ---- (1) reproduction of the paper's values
P = pd.read_csv(os.path.join(DIR, "paper_fixed_order_threshold_per_instance.csv")); P["fam"] = "k" + P.group.str[:1]
rows = []
X = R[R.scheme == "paper"].set_index(["fam", "seed", "T", "arm"])
for r in P.itertuples():
    for arm, ref in ((("vanilla" if r.baseline == "vanilla" else "problem"), r.baseline_mass), (f"m{ORDER[r.fam]}", r.catalyst_mass)):
        if r.baseline == "problem" and arm != "problem": continue
        key = (r.fam, r.seed, r.T, arm)
        if key not in X.index: continue
        x = X.loc[key]; col = f"{int(round(100 * r.rho_lo))}"
        for rule in ("b", "p"):
            v = x[rule + col]; rows.append(dict(fam=r.fam, T=r.T, lo=r.rho_lo, arm="catalyst" if arm[0] == "m" else arm, rule=rule, paper=ref, exact=v,
                                                z=(ref - v) / np.sqrt(max(v * (1 - v), 1e-12) / 1e4)))
Z = pd.DataFrame(rows)
if len(Z):
    Z.to_csv(os.path.join(OUT, "paper20_reproduction.csv"), index=False)
    print("\n(1) paper (10,000 shots) minus exact state of the same circuit, in units of the shot error; 1 is expected if the circuit is the same")
    for rule, name in (("b", "paper's histogram rule (bin centre >= threshold)"), ("p", "exact threshold E/E_0 >= threshold")):
        z = Z[Z.rule == rule]
        print(" ", name); print(z.groupby(["lo", "T"]).z.agg(n="size", rms=lambda v: np.sqrt((v ** 2).mean()), mean="mean", worst=lambda v: np.abs(v).max()).round(2).unstack("T").to_string())

# ---- (2) time-step convergence
print("\n(2) second-order scheme: |P(rho>=0.95) at dt - at the smallest dt run|, over instances and arms (max, median)")
S2 = sorted([s for s in R.scheme.unique() if s.startswith("s2_")], key=lambda s: float(s[3:]))
if len(S2) > 1:
    ref = R[R.scheme == S2[0]].set_index(["fam", "idx", "T", "arm"])
    for s in S2[1:] + ["paper"]:
        x = R[R.scheme == s].set_index(["fam", "idx", "T", "arm"]); c = x.index.intersection(ref.index)
        if len(c) == 0: continue
        d = (x.loc[c, ["p95", "pgs", "rho_mean"]] - ref.loc[c, ["p95", "pgs", "rho_mean"]]).abs(); rel = ((x.loc[c, "p95"] - ref.loc[c, "p95"]) / ref.loc[c, "p95"])
        g = pd.concat([d, rel.rename("rel_p95")], axis=1).reset_index().groupby("T")
        print(f"  {s} vs {S2[0]}  ({len(c)} runs)"); print(g.agg(p95_max=("p95", "max"), p95_med=("p95", "median"), pgs_max=("pgs", "max"), rho_max=("rho_mean", "max"), rel_p95_med=("rel_p95", "median"), rel_p95_min=("rel_p95", "min"), rel_p95_max=("rel_p95", "max")).round(4).to_string())

# ---- (3) headline numbers
print("\n(3) median over instances at rho >= 0.95: baseline, catalyst (paper's order), relative gain, share of instances improved")
rows = []
for (fam, scheme), g in R.groupby(["fam", "scheme"]):
    arm = f"m{ORDER[fam]}" if fam in ORDER else None
    if arm is None: continue
    for T, gt in g.groupby("T"):
        w = gt.pivot(index="idx", columns="arm", values="p95")
        if arm not in w or "vanilla" not in w: continue
        for base in ("vanilla", "problem"):
            if base not in w: continue
            rel = (w[arm] - w[base]) / w[base]
            rows.append(dict(fam=fam, scheme=scheme, T=T, base=base, n=len(w), base_med=w[base].median(), cat_med=w[arm].median(), rel_med=rel.median(), improved=(rel > 0).mean()))
for (fam, T, base), g in P[np.isclose(P.rho_lo, 0.95)].groupby(["fam", "T", "baseline"]):
    rows.append(dict(fam=fam, scheme="published", T=T, base=base, n=len(g), base_med=g.baseline_mass.median(), cat_med=g.catalyst_mass.median(), rel_med=g.rel_delta.median(), improved=(g.rel_delta > 0).mean()))
H = pd.DataFrame(rows).sort_values(["base", "fam", "T", "scheme"]); H.to_csv(os.path.join(OUT, "paper20_headline.csv"), index=False)
print(H.round(4).to_string(index=False))
