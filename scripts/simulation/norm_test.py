"""Fixed-norm ramps on all four families: is the decay of the catalyst's advantage with connectivity an effect of the coupling norm?

Same ramp as paper20_lam.py (Fig. 4): H(s) = -(1-s) sum X + s D, D = (H_P + lam C^(m)) sqrt(N / (S_J + lam^2 S_C)), so the diagonal part
has the Frobenius norm of the driver for every family, order and strength.  Here lam = 0 (H_P) and lam = 1 only, m = 2..5,
T = 2, 6, 10, on the 4-regular, 5-regular and complete-graph instances; the 3-regular values are read from paper20_lam_runs.csv.

    python3 scripts/simulation/norm_test.py --workers 4 --time-limit 165      # repeat until DONE (parts in data/results_n20/norm_parts), then --summary
"""
import os, sys, time, json, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np
import lib, qalib
import paper20_dyn as PD
import paper20_lam as PL

PARTS = os.path.join(PD.OUT, "norm_parts"); PL.PARTS = PARTS; PL.LAMS = (1.0,)          # module level: also set in spawned workers
FAMS = ("sk", "k4", "k5")


def work(args):
    return PL.work(args)


def summary():
    import glob, pandas as pd
    P = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(PARTS, "*.json")))]; D = pd.DataFrame([r for p in P for r in p["dyn"]]); S = pd.DataFrame([{k: v for k, v in r.items() if k != "ov"} for p in P for r in p["sta"]])
    D.to_csv(os.path.join(PD.OUT, "norm_test_runs.csv"), index=False); S.to_csv(os.path.join(PD.OUT, "norm_test_statics.csv"), index=False); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    L = pd.read_csv(os.path.join(PD.OUT, "paper20_lam_runs.csv")); L = L[(L.fam == "k3") & (L.lam.isin([0.0, 1.0]))]; R = pd.concat([L, D]); R["fam"] = pd.Categorical(R.fam, ["k3", "k4", "k5", "sk"])
    print(R.groupby(["fam", "m"], observed=True).idx.nunique().unstack("m").to_string()); print("scale (mean):"); print(S[S.ref == "HP"].groupby(["fam", "m"]).scale.mean().round(3).unstack("m").to_string())
    for T in (2.0, 6.0, 10.0):
        r = R[R["T"] == T]; b = r[r.m == 0].set_index(["fam", "idx"]); c = r[r.m > 0].set_index(["fam", "idx", "m"]); out = {}
        for sc in ("pgs_end", "p95_end", "pgs", "p95"):
            base = b[sc].reindex(c.index.droplevel("m")).values; d = c[sc] - base; g = lambda x: x.groupby(["fam", "m"], observed=True).mean()
            out[sc + " cat"] = g(c[sc]); out[sc + " plain"] = g(pd.Series(base, index=c.index)); out[sc + " adv"] = g(d); out[sc + " improved"] = g((d > 0).astype(float))
        print(f"\nfixed norm, T = {T:g}: H_P + C at strength 1, H_P, mean advantage, fraction of instances improved"); print(pd.DataFrame(out).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--time-limit", type=float, default=150.0); ap.add_argument("--last", type=int, default=200)
    ap.add_argument("--fams", default=",".join(FAMS)); ap.add_argument("--summary", action="store_true"); a = ap.parse_args(); os.makedirs(PARTS, exist_ok=True); t0 = time.time()
    if a.summary: summary(); sys.exit()
    PL.ramp(np.zeros(1 << PL.n), 0.2); jobs = [(f, i, m) for f in a.fams.split(",") for i in range(a.last) for m in (0, 2, 3, 4, 5)]
    todo = [j for j in jobs if not os.path.exists(os.path.join(PARTS, f"{j[0]}_{j[1]:03d}_m{j[2]}.json"))]; done = 0
    with Pool(a.workers) as pool:
        it = pool.imap_unordered(work, todo)
        for _ in range(len(todo)):
            try: done += it.next(timeout=max(1.0, a.time_limit - (time.time() - t0)))
            except Exception as e:
                print("stopped:", repr(e)[:300]); pool.terminate(); break
    left = len(todo) - done; print(f"{done} parts written in {time.time() - t0:.0f} s; {left} left of {len(jobs)}" + ("  DONE" if left == 0 else ""))
