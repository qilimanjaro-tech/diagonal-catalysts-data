"""Data of Fig. S4: unit-peak Frobenius norm of the catalyst C^(m) relative to H_P, per instance (unchanged from the original submission).

Both operators are normalised to unit peak absolute coupling, and the norm is taken over the couplings,
||W||_F,edges = sqrt(sum_{i<j} W_ij^2) (the full symmetric-matrix norm is larger by sqrt(2) for both, so the ratios are unchanged).
H_P is read from the frozen instances (data/instances_n20/paper20_k*.npz, key J); the catalyst norms and edge counts from the
catalyst fingerprints stored with them (columns mass_full, mass_new, mass_existing, edges_*), so no catalyst is rebuilt.

    python3 scripts/plotting/plot_frobenius.py [results_dir] [figure.pdf]
    # writes results_dir/per_instance_unit_peak_frobenius.csv, summary_unit_peak_frobenius.{csv,md}; figure.pdf only if given.
    # Fig. S4 itself is drawn from the per-instance csv by paper20_fig_supp_compact.py; figure.pdf is the violin plot of the
    # first revision (Fig. S9 there), kept as a quick check.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = sys.argv[1] if len(sys.argv) > 1 else "data/results_n20"
OUTF = sys.argv[2] if len(sys.argv) > 2 else None
DIR = "data/instances_n20"; ORDERS = [2, 3, 4, 5]
RUNS = {"k3": ("3-regular n=20", 4), "k4": ("4-regular n=20", 3), "k5": ("5-regular n=20", 2)}   # label, order used in the paper


def hp_unit_peak(J):
    v = J[np.triu_indices(J.shape[0], 1)]; nz = np.abs(v) > 1e-12; peak = np.abs(v[nz]).max()
    v = v / peak
    return float((v ** 2).sum()), float(peak), int(np.count_nonzero(np.abs(v) > 1e-12))


def collect():
    rows = []
    for fam, (label, sel) in RUNS.items():
        z = np.load(os.path.join(DIR, f"paper20_{fam}.npz")); cols = list(z["fingerprint_columns"])
        k = {c: cols.index(c) for c in ("mass_full", "mass_new", "mass_existing", "edges_full", "edges_new", "edges_existing")}
        for i in range(len(z["J"])):
            hm, hpk, he = hp_unit_peak(z["J"][i]); hf = np.sqrt(hm)
            for a, m in enumerate(ORDERS):
                fp = z["catalyst_fingerprint"][i, a]; cm, cn, ce = fp[k["mass_full"]], fp[k["mass_new"]], fp[k["mass_existing"]]
                rows.append(dict(group=fam, label=label, instance=int(z["instance_idx"][i]), seed=int(z["seed"][i]), n_qubits=20, order=m,
                                 selected_for_paper=m == sel, hp_peak_before_unit_norm=hpk, hp_edges=he, hp_mass_unit_peak=hm, hp_frob_unit_peak=hf,
                                 cat_mass_unit_peak=cm, cat_frob_unit_peak=np.sqrt(cm), cat_new_mass_unit_peak=cn, cat_new_frob_unit_peak=np.sqrt(cn),
                                 cat_existing_mass_unit_peak=ce, cat_existing_frob_unit_peak=np.sqrt(ce), cat_edges=int(fp[k["edges_full"]]),
                                 cat_new_edges=int(fp[k["edges_new"]]), cat_existing_edges=int(fp[k["edges_existing"]]),
                                 cat_over_hp_frob=np.sqrt(cm) / hf, cat_new_over_hp_frob=np.sqrt(cn) / hf, cat_over_hp_mass=cm / hm, cat_new_over_hp_mass=cn / hm))
    return pd.DataFrame(rows)


def summarize(df):
    out = []
    for (fam, m), g in df.groupby(["group", "order"], sort=False):
        r = g.cat_over_hp_frob; rn = g.cat_new_over_hp_frob
        out.append(dict(group=fam, label=g.label.iloc[0], order=m, selected_for_paper=bool(g.selected_for_paper.iloc[0]), n=len(g),
                        hp_frob_median=g.hp_frob_unit_peak.median(), cat_frob_median=g.cat_frob_unit_peak.median(),
                        cat_new_frob_median=g.cat_new_frob_unit_peak.median(), cat_over_hp_frob_median=r.median(),
                        cat_over_hp_frob_q25=r.quantile(0.25), cat_over_hp_frob_q75=r.quantile(0.75), frac_cat_frob_below_hp=(r < 1).mean(),
                        frac_cat_frob_above_hp=(r > 1).mean(), cat_new_over_hp_frob_median=rn.median(), frac_cat_new_frob_below_hp=(rn < 1).mean(),
                        cat_edges_median=g.cat_edges.median()))
    return pd.DataFrame(out)


def write_md(S, path):
    L = ["# Unit-peak Frobenius norm comparison (Fig. S4)", "",
         "Norm convention: `sqrt(sum_{i<j} W_ij^2)` after normalising each operator to peak `max|W_ij| = 1`.",
         "Values below one mean the reinforced-problem control `C = H_P` has the larger ZZ-coupling norm.", "",
         "| graph | order | selected | median ||Hp|| | median ||C|| | median ||C_new|| | median ||C||/||Hp|| | IQR ratio | C below Hp | median ||C_new||/||Hp|| | C_new below Hp |",
         "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in S.iterrows():
        L.append(f"| {r.label} | {r.order} | {'yes' if r.selected_for_paper else ''} | {r.hp_frob_median:.3f} | {r.cat_frob_median:.3f} | "
                 f"{r.cat_new_frob_median:.3f} | {r.cat_over_hp_frob_median:.3f} | {r.cat_over_hp_frob_q25:.3f}--{r.cat_over_hp_frob_q75:.3f} | "
                 f"{100 * r.frac_cat_frob_below_hp:.0f}% | {r.cat_new_over_hp_frob_median:.3f} | {100 * r.frac_cat_new_frob_below_hp:.0f}% |")
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(L) + "\n")


def plot(df):
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2), sharey=True, constrained_layout=True)
    colors = ["#1d4ed8", "#059669", "#c2410c", "#7c3aed"]
    for ax, (fam, (label, sel)) in zip(axes, RUNS.items()):
        data = [df[(df.group == fam) & (df.order == m)].cat_over_hp_frob.values for m in ORDERS]
        parts = ax.violinplot(data, positions=ORDERS, widths=0.7, showmeans=False, showmedians=True)
        for body, c in zip(parts["bodies"], colors):
            body.set_facecolor(c); body.set_edgecolor("black"); body.set_alpha(0.35)
        for key in ("cmedians", "cbars", "cmins", "cmaxes"):
            parts[key].set_color("black"); parts[key].set_linewidth(0.8)
        ax.axvspan(sel - 0.45, sel + 0.45, color="#fde68a", alpha=0.35, zorder=-1)
        ax.axhline(1.0, color="black", lw=1.0, ls="--")
        ax.set_xticks(ORDERS); ax.set_xlabel("path order $m$"); ax.set_title(label); ax.grid(axis="y", alpha=0.25)
        ax.text(sel, 0.54, "paper\norder", ha="center", va="bottom", fontsize=7, color="#78350f")
    axes[0].set_ylabel(r"$\|C_m\|_{F,\mathrm{edges}} / \|H_P\|_{F,\mathrm{edges}}$")
    fig.savefig(OUTF); plt.close(fig)


if __name__ == "__main__":
    df = collect(); S = summarize(df)
    df.to_csv(os.path.join(RES, "per_instance_unit_peak_frobenius.csv"), index=False, lineterminator="\n")
    S.to_csv(os.path.join(RES, "summary_unit_peak_frobenius.csv"), index=False, lineterminator="\n")
    write_md(S, os.path.join(RES, "summary_unit_peak_frobenius.md"))
    print(f"wrote {RES}/per_instance_unit_peak_frobenius.csv, summary_unit_peak_frobenius.{{csv,md}}")
    if OUTF:
        plot(df); print(f"wrote {OUTF}")
