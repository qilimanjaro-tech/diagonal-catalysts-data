"""Summary of spectra20.py: instantaneous spectrum and populations of the fixed-strength ramp at 20 spins.

Writes data/results_spectra20/spectra20_instances.csv (one row per instance and arm) and spectra20_profiles.npz (arrays [arm, instance, grid]).
Per instance and arm: minimum gap and its position, adiabatic sensitivity |<1|dH/ds|0>|/gap^2 at the minimum gap and its maximum over the
grid, s_loc (first grid point where the instantaneous ground state has weight >= 0.5 on the optimum of the final Hamiltonian),
ground-state population at the end of the grid (s = 0.975) for T = 2, 6, 10, final probability of the optimum.

    python3 scripts/simulation/spectra20_summary.py [results dir] [output dir]   # both default to data/results_spectra20
    The numbers quoted in the text for Fig. 5 are printed; make_figures.sh writes the tables to output/ so that data/ is left unchanged.
"""
import os, sys, glob, json
import numpy as np, pandas as pd
O = sys.argv[1] if len(sys.argv) > 1 else "data/results_spectra20"; W_OUT = sys.argv[2] if len(sys.argv) > 2 else O; GRID = np.arange(2, 40) / 40.0; ARMS = ["HP", "m2", "m4"]; TIMES = (2, 6, 10)
P = {}; 
for f in sorted(glob.glob(os.path.join(O, "parts", "*.json"))):
    a = json.load(open(f)); P[(a["idx"], a["arm"])] = a
idx = sorted({k[0] for k in P if all((k[0], arm) in P for arm in ARMS)}); rows = []
A = {q: np.zeros((len(ARMS), len(idx), len(GRID))) for q in ["gap", "gap2", "sens", "w_opt", "d_mean"] + [f"pop0_T{T}" for T in TIMES] + [f"pop1_T{T}" for T in TIMES]}
for ai, arm in enumerate(ARMS):
    for ii, i in enumerate(idx):
        a = P[(i, arm)]; E = np.array(a["E"]); gap = E[:, 1] - E[:, 0]; c = np.array(a["coupling"]); w = np.array(a["w_opt"])
        A["gap"][ai, ii] = gap; A["gap2"][ai, ii] = E[:, 2] - E[:, 0]; A["sens"][ai, ii] = c / gap ** 2; A["w_opt"][ai, ii] = w; A["d_mean"][ai, ii] = a["d_mean"]
        for T in TIMES:
            pp = np.array(a[f"pop_T{T}"]); A[f"pop0_T{T}"][ai, ii] = pp[:, 0]; A[f"pop1_T{T}"][ai, ii] = pp[:, 1]
        loc = np.flatnonzero(w >= 0.5); r = dict(idx=i, arm=arm, gap_min=a["gap_min"], s_min=a["s_min"], sens_at_min=a["sens_at_min"], sens_max=max(a["sens_grid_max"], a["sens_at_min"]),
                                              s_loc=float(GRID[loc[0]]) if len(loc) else np.nan, displaced=a["displaced"], classical_gap=a["classical_gap"])
        for T in TIMES: r.update({f"pown_T{T}": a[f"pown_T{T}"], f"pop0_end_T{T}": float(np.array(a[f"pop_T{T}"])[-1, 0]), f"pop0_half_T{T}": float(np.array(a[f"pop_T{T}"])[18, 0])})
        rows.append(r)
R = pd.DataFrame(rows); os.makedirs(W_OUT, exist_ok=True); R.to_csv(os.path.join(W_OUT, "spectra20_instances.csv"), index=False, lineterminator="\n"); np.savez_compressed(os.path.join(W_OUT, "spectra20_profiles.npz"), grid=GRID, arms=np.array(ARMS), idx=np.array(idx), **A)
pd.set_option("display.width", 220); print(len(idx), "instances with all arms")
cols = ["gap_min", "s_min", "sens_at_min", "sens_max", "s_loc"] + [f"pop0_end_T{T}" for T in TIMES] + [f"pown_T{T}" for T in TIMES]
print("medians"); print(R.groupby("arm")[cols].median().loc[ARMS].round(3).to_string()); print("means"); print(R.groupby("arm")[cols].mean().loc[ARMS].round(3).to_string())
W = {c: R.pivot(index="idx", columns="arm", values=c) for c in cols}
for arm in ("m2", "m4"):
    print(f"\n{arm} against HP, paired over instances:")
    print("  gap_min larger in %.0f%%, median ratio %.2f | sens_max smaller in %.0f%%, median ratio %.2f | s_loc earlier in %.0f%%, median shift %+.3f" % (
        100 * (W["gap_min"][arm] > W["gap_min"]["HP"]).mean(), (W["gap_min"][arm] / W["gap_min"]["HP"]).median(), 100 * (W["sens_max"][arm] < W["sens_max"]["HP"]).mean(), (W["sens_max"][arm] / W["sens_max"]["HP"]).median(),
        100 * (W["s_loc"][arm] < W["s_loc"]["HP"]).mean(), (W["s_loc"][arm] - W["s_loc"]["HP"]).median()))
    for T in TIMES:
        d = W[f"pown_T{T}"][arm] - W[f"pown_T{T}"]["HP"]; x = np.log(W["sens_max"][arm] / W["sens_max"]["HP"]); g = np.log(W["gap_min"][arm] / W["gap_min"]["HP"])
        print(f"  T={T}: pown gain mean {d.mean():+.3f}, positive in {100 * (d > 0).mean():.0f}% | Spearman of the gain with log sens ratio {d.corr(x, method='spearman'):+.2f}, with log gap ratio {d.corr(g, method='spearman'):+.2f}")
print("\nacross all instance-arm pairs: Spearman(pown, sens_max) at T = 2, 6, 10:", [round(R[f"pown_T{T}"].corr(R.sens_max, method="spearman"), 2) for T in TIMES], "; (pown, gap_min):", [round(R[f"pown_T{T}"].corr(R.gap_min, method="spearman"), 2) for T in TIMES])
print("ground-state population at the end of the grid vs final probability of the optimum (T = 10): Spearman %.2f" % R.pop0_end_T10.corr(R.pown_T10, method="spearman"))
