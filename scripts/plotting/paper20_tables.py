"""Numbers quoted in the manuscript, from the exact runs (paper20_dyn.py, scheme s2_0.1), next to the published ones
(10,000 shots of the dt = 0.1 circuit, histogram thresholds).

For every family, order and T: medians of P(rho >= 0.90, 0.95, 0.98) and of P(delta <= 2), the paired relative gain over
the uncatalysed anneal and over C = H_P (median, quartiles), the median absolute gain and the share of instances improved.

    python3 scripts/plotting/paper20_tables.py        # data/results_n20/paper20_tables.csv, paper20_tables.md
"""
import os
import numpy as np, pandas as pd
DIR = "data/instances_n20"; OUT = "data/results_n20"; ORDER = {"k3": 4, "k4": 3, "k5": 2, "sk": 2}
LABEL = {"k3": "3-regular", "k4": "4-regular", "k5": "5-regular", "sk": "complete"}
R = pd.read_csv(os.path.join(OUT, "paper20_runs.csv")); R = R[R.scheme == "s2_0.1"].copy(); R["d2"] = R.ham0 + R.ham1 + R.ham2
rows = []
for (fam, T), g in R.groupby(["fam", "T"]):
    for obs in ("p90", "p95", "p98", "d2", "pgs"):
        w = g.pivot(index="idx", columns="arm", values=obs)
        for arm in [a for a in w.columns if a.startswith("m")]:
            for base in ("vanilla", "problem"):
                v = w[[arm, base]].dropna(); rel = (v[arm] - v[base]) / v[base]; ad = v[arm] - v[base]
                rows.append(dict(fam=fam, order=int(arm[1:]), fixed=int(arm[1:]) == ORDER[fam], T=T, obs=obs, base=base, n=len(v), base_med=v[base].median(), cat_med=v[arm].median(),
                                 abs_med=ad.median(), rel_med=rel.median(), rel_q25=rel.quantile(0.25), rel_q75=rel.quantile(0.75), improved=(ad > 0).mean()))
        v = w[["problem", "vanilla"]].dropna(); rel = (v.problem - v.vanilla) / v.vanilla
        rows.append(dict(fam=fam, order=0, fixed=False, T=T, obs=obs, base="vanilla", n=len(v), base_med=v.vanilla.median(), cat_med=v.problem.median(), abs_med=(v.problem - v.vanilla).median(),
                         rel_med=rel.median(), rel_q25=rel.quantile(0.25), rel_q75=rel.quantile(0.75), improved=(rel > 0).mean()))
Tb = pd.DataFrame(rows); Tb.to_csv(os.path.join(OUT, "paper20_tables.csv"), index=False)

pub = []
P = pd.read_csv(os.path.join(DIR, "paper_fixed_order_threshold_per_instance.csv")); P["fam"] = "k" + P.group.str[:1]
for (fam, base, T, lo), g in P.groupby(["fam", "baseline", "T", "rho_lo"]):
    pub.append(dict(fam=fam, T=T, obs=f"p{int(round(100 * lo))}", base=base, pub_base_med=g.baseline_mass.median(), pub_cat_med=g.catalyst_mass.median(), pub_abs_med=g.abs_delta.median(),
                    pub_rel_med=g.rel_delta.median(), pub_improved=(g.abs_delta > 0).mean()))
Hm = pd.read_csv(os.path.join(DIR, "paper_hamming_delta_le2_per_instance.csv")); Hm["fam"] = "k" + Hm.group.str[:1]
for (fam, base, T), g in Hm.groupby(["fam", "baseline", "T"]):
    pub.append(dict(fam=fam, T=T, obs="d2", base=base, pub_base_med=g.baseline_mass.median(), pub_cat_med=g.catalyst_mass.median(), pub_abs_med=g.abs_delta.median(),
                    pub_rel_med=g.rel_delta.median(), pub_improved=(g.abs_delta > 0).mean()))
Pb = pd.DataFrame(pub)
F = Tb[Tb.fixed].merge(Pb, on=["fam", "T", "obs", "base"], how="left")
F.to_csv(os.path.join(OUT, "paper20_tables_fixed_order.csv"), index=False)

pc = lambda x: "" if pd.isna(x) else f"{100 * x:+.0f}%"
with open(os.path.join(OUT, "paper20_tables.md"), "w") as fh:
    fh.write("# Exact rerun against the published numbers (paper's order per family)\n\n")
    fh.write("Exact: full state vector, second-order splitting, dt = 0.1, thresholds on the exact energies. Published: 10,000 shots of the first-order dt = 0.1 circuit, thresholds on a 400-bin histogram.\n\n")
    fh.write("| graph | order | observable | baseline | T | baseline median (pub.) | catalyst median (pub.) | median abs. gain (pub.) | median rel. gain (pub.) | IQR rel. gain | improved (pub.) |\n|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
    name = {"p90": "P(rho>=0.90)", "p95": "P(rho>=0.95)", "p98": "P(rho>=0.98)", "d2": "P(delta<=2)", "pgs": "P(optimum)"}
    for r in F.sort_values(["fam", "base", "obs", "T"]).itertuples():
        b = "vanilla" if r.base == "vanilla" else "C=H_P"; f4 = lambda x: "" if pd.isna(x) else f"{x:.4f}"
        fh.write(f"| {LABEL[r.fam]} | {r.order} | {name[r.obs]} | {b} | {r.T:g} | {r.base_med:.4f} ({f4(r.pub_base_med)}) | {r.cat_med:.4f} ({f4(r.pub_cat_med)}) | {r.abs_med:+.4f} ({'' if pd.isna(r.pub_abs_med) else f'{r.pub_abs_med:+.4f}'}) | "
                 f"{pc(r.rel_med)} ({pc(r.pub_rel_med)}) | {pc(r.rel_q25)} to {pc(r.rel_q75)} | {100 * r.improved:.0f}% ({'' if pd.isna(r.pub_improved) else f'{100 * r.pub_improved:.0f}%'}) |\n")
    fh.write("\n# Median relative gain in P(rho>=0.95) over the uncatalysed anneal, by order\n\n| graph | T | order 2 | order 3 | order 4 | order 5 | C=H_P |\n|---|---:|---:|---:|---:|---:|---:|\n")
    q = Tb[(Tb.obs == "p95") & (Tb.base == "vanilla")]
    for (fam, T), g in q.groupby(["fam", "T"]):
        d = g.set_index("order").rel_med; fh.write(f"| {LABEL[fam]} | {T:g} | " + " | ".join(pc(d.get(o, np.nan)) for o in (2, 3, 4, 5, 0)) + " |\n")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print(F[(F.obs.isin(["p95", "d2"]))][["fam", "order", "obs", "base", "T", "base_med", "pub_base_med", "cat_med", "pub_cat_med", "abs_med", "pub_abs_med", "rel_med", "pub_rel_med", "rel_q25", "rel_q75", "improved", "pub_improved"]].round(3).to_string(index=False))
