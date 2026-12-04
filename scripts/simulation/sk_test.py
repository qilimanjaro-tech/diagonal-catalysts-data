"""Complete graph as the limit of saturation: does the catalyst still deepen the optimum, and does the fixed-strength ramp still gain?

Statics on the paper's 20-spin instances of all four families (k3, k4, k5, sk), for H_P (m = 0) and H_P + C^(m), m = 2..5:
    couplers, S_C/S_J, gamma, frust = (1 - |E_min|/sum|W_ij|)/2, ratio = sum|W_ij|/sqrt(sum W_ij^2), depth = |E_min|/sqrt(sum W_ij^2),
    displaced / dist / penalty of the optimum of H_P + C relative to that of H_P, shell overlaps about both optima (paper20_ramp.overlaps),
    and frust / depth of the catalyst alone.
Dynamics on the complete graph only (the regular families are in paper20_ramp_runs.csv): linear ramp, second-order, dt = 0.1, T = 2, 6, 10,
arms as in paper20_ramp.py: bare (H_P), cat (H_P + C^(m), strength 1), matched (H_P rescaled to the Frobenius norm of H_P + C^(m)).

    python3 scripts/simulation/sk_test.py --workers 4 --time-limit 165      # repeat until DONE (parts in data/results_n20/sk_parts), then --summary
"""
import os, sys, time, json, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np
import lib, qalib
import paper20_dyn as PD
import paper20_ramp as PR
import paper20_lam as PL

PARTS = os.path.join(PD.OUT, "sk_parts"); N = 20; n = 19; FAMS = ("sk", "k3", "k4", "k5"); IU = np.triu_indices(N, 1)


def shape(W, Emin, tag=""):
    c = W[IU]; A = float(np.abs(c).sum()); S = float((c ** 2).sum())
    return {"couplers" + tag: int((np.abs(c) > 1e-12).sum()), "frust" + tag: 0.5 * (1 - abs(Emin) / A), "ratio" + tag: A / np.sqrt(S), "depth" + tag: abs(Emin) / np.sqrt(S)}


def ovs(W, x, tag):
    ov, _ = PR.overlaps(W, PR.state(x)); return {"inner" + tag: float(np.mean(ov[:4])), "outer" + tag: float(np.mean(ov[8:])), "all" + tag: float(np.mean(ov))}


def work(args):
    fam, i = args; path = os.path.join(PARTS, f"{fam}_{i:03d}.json")
    if os.path.exists(path): return 0
    J = np.load(os.path.join(PD.DIR, f"paper20_{fam}.npz"))["J"][i]; base = dict(fam=fam, idx=i); sta = []; dyn = []
    EP = np.ascontiguousarray(qalib.diag_energy(n, *qalib.sector_fields(J))); E0 = float(EP.min()); xP = int(np.argmin(EP)); SJ = float((J[IU] ** 2).sum())
    sta.append(dict(**base, m=0, **shape(J, E0), **ovs(J, xP, "_HP"), **ovs(J, xP, "_end"), displaced=False, dist=0, penalty=0.0, gamma=0.0, SC_over_SJ=0.0))
    if fam == "sk":
        for T in PD.TIMES:
            p = PL.ramp(EP, T); dyn.append(dict(**base, m=0, arm="bare", scale=1.0, T=T, **PR.scores(p, EP, ""), **PR.scores(p, EP, "_end")))
    for m in (2, 3, 4, 5):
        C = PD.catalyst(J, m)
        if i == 0 and fam == "k3" and m < 5: assert np.abs(C - qalib.open_path(J, m)).max() < 1e-12
        EC = qalib.diag_energy(n, *qalib.sector_fields(C)); Et = np.ascontiguousarray(EP + EC); xe = int(np.argmin(Et)); d = bin(xe ^ xP).count("1"); d = min(d, N - d); SC = float((C[IU] ** 2).sum())
        sta.append(dict(**base, m=m, **shape(J + C, float(Et.min())), **shape(C, float(EC.min()), "_C"), **ovs(J + C, xP, "_HP"), **ovs(J + C, xe, "_end"),
                        displaced=bool(xe != xP), dist=int(d), penalty=float((EP[xe] - E0) / abs(E0)), gamma=float(EC[xP] / E0), SC_over_SJ=SC / SJ))
        if fam == "sk":
            c = float(np.sqrt(1.0 + SC / SJ))
            if i == 0 and m == 2: assert np.abs(PL.ramp(Et, 2.0) - np.abs(PD.evolve_s2(Et, Et, 0.0, 2.0, 0.1)) ** 2).max() < 1e-10
            for T in PD.TIMES:
                p = PL.ramp(Et, T); dyn.append(dict(**base, m=m, arm="cat", scale=1.0, T=T, **PR.scores(p, EP, ""), **PR.scores(p, Et, "_end")))
                p = PL.ramp(c * EP, T); dyn.append(dict(**base, m=m, arm="matched", scale=c, T=T, **PR.scores(p, EP, ""), **PR.scores(p, EP, "_end")))
    with open(path + ".tmp", "w") as fh: json.dump(dict(sta=sta, dyn=dyn), fh)
    os.replace(path + ".tmp", path); return 1


def summary():
    import glob, pandas as pd
    P = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(PARTS, "*.json")))]; S = pd.DataFrame([r for p in P for r in p["sta"]]); D = pd.DataFrame([r for p in P for r in p["dyn"]])
    S.to_csv(os.path.join(PD.OUT, "sk_test_statics.csv"), index=False); D.to_csv(os.path.join(PD.OUT, "sk_test_runs.csv"), index=False); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    print(S.groupby("fam").idx.nunique().to_dict(), " ramps:", D.idx.nunique() if len(D) else 0)
    S["fam"] = pd.Categorical(S.fam, ["k3", "k4", "k5", "sk"]); h = S[S.m == 0].set_index(["fam", "idx"]); S = S.join(h[["depth", "frust"]].rename(columns=lambda c: c + "_HP0"), on=["fam", "idx"]); S["d_depth"] = S.depth - S.depth_HP0
    cols = ["couplers", "SC_over_SJ", "gamma", "frust", "ratio", "depth", "d_depth", "frust_C", "depth_C", "displaced", "dist", "penalty", "inner_HP", "outer_HP", "all_HP", "inner_end", "outer_end", "all_end"]
    print("\nstatics (means)"); print(S.groupby(["fam", "m"], observed=True)[cols].mean().round(3).to_string())
    print("\nfraction of instances with a deeper optimum than H_P (d_depth > 0)"); print((S[S.m > 0].d_depth > 0).groupby([S.fam, S.m], observed=True).mean().round(2).unstack("m").to_string())
    R = pd.concat([pd.read_csv(os.path.join(PD.OUT, "paper20_ramp_runs.csv")), D]); R["fam"] = pd.Categorical(R.fam, ["k3", "k4", "k5", "sk"])
    for T in (6.0, 10.0):
        r = R[(R["T"] == T) & (R.arm != "bare")]; out = {}
        for sc in ("pgs_end", "p95_end", "pgs", "p95"):
            p = r.pivot(index=["fam", "idx", "m"], columns="arm", values=sc); d = p["cat"] - p["matched"]; g = lambda x: x.groupby(["fam", "m"], observed=True).mean()
            out[sc + " cat"] = g(p["cat"]); out[sc + " matched"] = g(p["matched"]); out[sc + " adv"] = g(d); out[sc + " improved"] = g((d > 0).astype(float))
        print(f"\nramp at strength 1, T = {T:g}: cat, norm-matched H_P, mean advantage, fraction improved"); print(pd.DataFrame(out).round(3).to_string())
    r = R[(R["T"] == 10.0) & (R.arm != "bare")]; p = r.pivot(index=["fam", "idx", "m"], columns="arm", values="pgs_end"); X = S[S.m > 0].set_index(["fam", "idx", "m"]).join((p["cat"] - p["matched"]).rename("adv")).join(p["cat"].rename("own"))
    sp = lambda a, b: a.corr(b, method="spearman"); G = X.groupby(["fam", "m"], observed=True)[["depth", "d_depth", "own", "adv"]].mean()
    print("\nT = 10, across the 16 family-order cells: Spearman(own, depth) %+.2f, (adv, d_depth) %+.2f;  pooled over instances (n=%d): (own, depth) %+.2f, (adv, d_depth) %+.2f" % (sp(G.own, G.depth), sp(G.adv, G.d_depth), len(X.dropna()), sp(X.own, X.depth), sp(X.adv, X.d_depth)))
    print("within each cell, Spearman(adv, d_depth):"); print(X.groupby(["fam", "m"], observed=True).apply(lambda g: sp(g.adv, g.d_depth)).round(2).unstack("m").to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--time-limit", type=float, default=150.0); ap.add_argument("--last", type=int, default=200)
    ap.add_argument("--fams", default=",".join(FAMS)); ap.add_argument("--summary", action="store_true"); a = ap.parse_args(); os.makedirs(PARTS, exist_ok=True); t0 = time.time()
    if a.summary: summary(); sys.exit()
    PL.ramp(np.zeros(1 << n), 0.2); jobs = [(f, i) for f in a.fams.split(",") for i in range(a.last)]; todo = [j for j in jobs if not os.path.exists(os.path.join(PARTS, f"{j[0]}_{j[1]:03d}.json"))]; done = 0
    with Pool(a.workers) as pool:
        it = pool.imap_unordered(work, todo)
        for _ in range(len(todo)):
            try: done += it.next(timeout=max(1.0, a.time_limit - (time.time() - t0)))
            except Exception as e:
                print("stopped:", repr(e)[:300]); pool.terminate(); break
    left = len(todo) - done; print(f"{done} parts written in {time.time() - t0:.0f} s; {left} left of {len(jobs)}" + ("  DONE" if left == 0 else ""))
