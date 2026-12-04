"""Fine energy histograms of the final state for the redistribution figure (Fig. 3): same runs as paper20_dyn.py
(scheme s2_0.1, all arms), storing per instance the probability in 500 bins of rho = E/E_0 of width 0.002 on [0, 1]
(index 0 of the stored array holds rho < 0, indices 1..500 the bins) and in Hamming shells 0..10.

    python3 scripts/simulation/paper20_hist.py --fams k3 --workers 4 --time-limit 150      # repeat until DONE; data/results_n20/hist_parts
"""
import os, time, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np
import lib, qalib
import paper20_dyn as PD

PARTS = os.path.join(PD.OUT, "hist_parts"); NB = 500; ARMS = ["vanilla", "m2", "m3", "m4", "m5", "problem"]


def work(args):
    fam, i = args; path = os.path.join(PARTS, f"{fam}_{i:03d}.npz")
    if os.path.exists(path):
        return 0
    S = PD.setup(fam, i); EP = S["EP"]; n = PD.n; rho = S["rho"]
    b = np.clip(np.floor(rho * NB + 1e-9).astype(np.int64), -1, NB - 1) + 1          # 0: rho < 0; 1..NB: [0, 1]
    H = np.zeros((len(ARMS), len(PD.TIMES), NB + 1)); D = np.zeros((len(ARMS), len(PD.TIMES), 11))
    for a, arm in enumerate(ARMS):
        if arm == "vanilla": EC, lam = EP, 0.0
        elif arm == "problem": EC, lam = EP, 1.0
        else: EC, lam = np.ascontiguousarray(qalib.diag_energy(n, *qalib.sector_fields(qalib.open_path(S["J"], int(arm[1:]))))), 1.0
        for t, T in enumerate(PD.TIMES):
            p = np.abs(PD.evolve_s2(EP, EC, lam, T, 0.1)) ** 2
            H[a, t] = np.bincount(b, weights=p, minlength=NB + 1); D[a, t] = np.bincount(S["ham"], weights=p, minlength=11)
    np.savez_compressed(path + ".tmp.npz", rho_hist=H, ham=D, seed=S["seed"], arms=np.array(ARMS), times=np.array(PD.TIMES)); os.replace(path + ".tmp.npz", path)
    return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fams", default="k3"); ap.add_argument("--first", type=int, default=0); ap.add_argument("--last", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--time-limit", type=float, default=150.0)
    a = ap.parse_args(); os.makedirs(PARTS, exist_ok=True); t0 = time.time()
    psi = np.full(1 << PD.n, 1.0 / np.sqrt(1 << PD.n), dtype=np.complex128); qalib._xrot(psi, PD.n, 1.0, 0.0, True); qalib._phase(psi, psi.real.copy(), psi.real.copy(), 0.0, 0.0)
    jobs = [(f, i) for i in range(a.first, a.last) for f in a.fams.split(",")]
    todo = [j for j in jobs if not os.path.exists(os.path.join(PARTS, f"{j[0]}_{j[1]:03d}.npz"))]; done = 0
    with Pool(a.workers) as pool:
        it = pool.imap_unordered(work, todo)
        for _ in range(len(todo)):
            try:
                done += it.next(timeout=max(1.0, a.time_limit - (time.time() - t0)))
            except Exception:
                pool.terminate(); break
    left = len(todo) - done
    print(f"{done} parts written in {time.time() - t0:.0f} s; {left} left of {len(jobs)}" + ("  DONE" if left == 0 else ""))
