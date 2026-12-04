"""Checks on the paper's own 20-spin instances (data/instances_n20, extracted from the public data repository
qilimanjaro-tech/diagonal-catalysts-data, commit b16fd108): (1) the shipped generator qalib.open_path reproduces the catalysts of
the paper (path count, peak of the projected raw catalyst, number of couplers, sum of C_ij^2, stored per instance and order);
(2) the second-order anneal of qalib against the paper's 10,000-shot values (they differ: the published circuit is the scheme "paper" of paper20_dyn.py).

    python3 scripts/simulation/paper20_check.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np, pandas as pd
import lib, qalib, point1lib

DIR = "data/instances_n20"


def fingerprint(args):
    fam, i = args
    z = np.load(os.path.join(DIR, f"paper20_{fam}.npz")); J = z["J"][i]; iu = np.triu_indices(20, 1); j = J[iu]; out = []
    for m in (2, 3, 4, 5):
        raw, count = point1lib.paths_raw(J, m); c = raw[iu]; res = c - (c @ j) / (j @ j) * j; C = res / np.abs(res).max()
        out.append([count, 0.5 * np.abs(res).max(), np.count_nonzero(np.abs(C) > 1e-12), (C ** 2).sum()])     # stored: half our raw peak, sum of C^2
    return fam, i, np.array(out), z["catalyst_fingerprint"][i][:, [0, 1, 2, 5]]


def dyn(args):
    fam, i, m = args
    z = np.load(os.path.join(DIR, f"paper20_{fam}.npz")); J = z["J"][i]; seed = int(z["seed"][i]); n = 19
    EP = qalib.diag_energy(n, *qalib.sector_fields(J)); r = EP / EP.min(); top = r >= 0.95 - 1e-12
    EC = qalib.diag_energy(n, *qalib.sector_fields(qalib.open_path(J, m))); rows = []
    for T in (2, 6, 10):
        for dt in (0.1, 0.05):
            for arm, ec in (("vanilla", None), ("catalyst", EC)):
                psi, _, _ = qalib.anneal(n, EP, ec, T, dt=dt, flipall=True)
                rows.append(dict(fam=fam, seed=seed, m=m, T=T, dt=dt, arm=arm, P095=float((np.abs(psi) ** 2)[top].sum())))
    return rows


if __name__ == "__main__":
    qalib.anneal(5, np.zeros(32), None, 0.5, flipall=True)
    with Pool(4) as pool:
        worst = {}
        for fam, i, mine, paper in pool.imap_unordered(fingerprint, [(f, i) for f in ("k3", "k4", "k5") for i in range(200)], chunksize=10):
            rel = np.abs(mine - paper) / np.maximum(np.abs(paper), 1e-12)
            worst[fam] = np.maximum(worst.get(fam, 0), rel.max(0))
        for fam in worst: print("catalyst fingerprint", fam, "worst relative difference over 200 instances and orders 2-5 [paths, raw peak, couplers, sum C^2]:", worst[fam])
        jobs = [("k3", i, 4) for i in range(4)] + [("k4", i, 3) for i in range(3)] + [("k5", i, 2) for i in range(3)]
        R = pd.DataFrame([r for rows in pool.imap_unordered(dyn, jobs) for r in rows])
    P = pd.read_csv(os.path.join(DIR, "paper_fixed_order_threshold_per_instance.csv")); P = P[(P.rho_lo == 0.95) & (P.baseline == "vanilla")]
    P["fam"] = P.group.str[:1].map({"3": "k3", "4": "k4", "5": "k5"})
    out = []
    for (fam, seed, T), g in R.groupby(["fam", "seed", "T"]):
        p = P[(P.fam == fam) & (P.seed == seed) & (P["T"] == T)].iloc[0]
        for arm, ref in (("vanilla", p.baseline_mass), ("catalyst", p.catalyst_mass)):
            row = dict(fam=fam, seed=seed, T=T, arm=arm, paper_shots=ref)
            for dt in (0.1, 0.05):
                v = g[(g.arm == arm) & (g.dt == dt)].P095.iloc[0]; row[f"exact_dt{dt}"] = v
                row[f"z_dt{dt}"] = (ref - v) / np.sqrt(max(v * (1 - v), 1e-9) / 10000)
            out.append(row)
    O = pd.DataFrame(out); pd.set_option("display.width", 200); print(O.round(4).to_string(index=False))
    print("standardised differences (paper shots minus exact) / binomial error: rms", {c: round(float(np.sqrt((O[c] ** 2).mean())), 2) for c in ("z_dt0.1", "z_dt0.05")},
          "max |z|", {c: round(float(O[c].abs().max()), 2) for c in ("z_dt0.1", "z_dt0.05")})
    print("exact dt 0.1 against dt 0.05: max absolute difference", float((O["exact_dt0.1"] - O["exact_dt0.05"]).abs().max()))
