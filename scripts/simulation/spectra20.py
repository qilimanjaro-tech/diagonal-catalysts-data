"""Instantaneous spectrum and time-resolved populations for the fixed-strength ramp at 20 spins (referee point II.A).

H(s) = -(1-s) sum_i X_i + s D,   D = eta (H_P + lam C^(m)),   eta = sqrt(N / (S_J + lam^2 S_C))    (Eq. (ramp) of the manuscript, equal norm)
in the spin-flip-symmetric sector (2^19 states). Arms: lam = 0 (H_P), and lam = 1 for the orders in --orders (default 2, 4).
3-regular instances of data/instances_n20 (frozen, the paper's instances). Per instance and arm, on the grid s = j/40, j = 2..39:
    E0, E1, E2 (Lanczos); coupling |<1|dH/ds|0>|; weight of the instantaneous ground state on the optimum of D and its mean Hamming
    distance to it; populations of the two lowest instantaneous levels during ramps of duration T = 2, 6, 10 (second-order splitting,
    1, 2, 3 steps per grid interval, i.e. dt = 0.05, 0.075, 0.083); final probability of the optimum of D.
Refined minimum of E1 - E0 and the adiabatic sensitivity |<1|dH/ds|0>| / (E1 - E0)^2 on the grid and at the refined minimum.

    python3 scripts/simulation/spectra20.py --workers 4 --time-limit 150      # repeat until DONE; parts in data/results_spectra20/parts
"""
import os, sys, time, json, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.optimize import minimize_scalar
import lib, qalib
import paper20_dyn as PD

OUT = "data/results_spectra20"; PARTS = os.path.join(OUT, "parts"); N = 20; n = 19; SIZE = 1 << n; GRID = np.arange(2, 40) / 40.0; TIMES = (2.0, 6.0, 10.0); SUB = {2.0: 1, 6.0: 2, 10.0: 3}; K = 3
_HX = [None]


def hx():
    if _HX[0] is None:
        codes = np.arange(SIZE, dtype=np.int32); rows = np.repeat(codes, N)
        cols = np.concatenate([codes[:, None] ^ (1 << np.arange(n, dtype=np.int32))[None, :], (codes ^ (SIZE - 1))[:, None]], axis=1).ravel()
        _HX[0] = sp.csr_matrix((-np.ones(len(rows)), (rows, cols)), shape=(SIZE, SIZE))
    return _HX[0]


def lowest(s, D, v0=None):
    w, v = eigsh((1 - s) * hx() + sp.diags(s * D), k=K, which="SA", tol=1e-8, ncv=24, v0=v0, maxiter=20000); o = np.argsort(w)
    return w[o], v[:, o]


def advance(psi, D, s0, s1, T, nsub):
    """Second-order split steps of the ramp from s0 to s1 (nsub steps)."""
    h = T * (s1 - s0) / nsub
    for k in range(nsub):
        s = s0 + (k + 0.5) * (s1 - s0) / nsub; ph = np.exp(-0.5j * h * s * D); th = (1.0 - s) * h
        psi *= ph; qalib._xrot(psi, n, np.cos(th), np.sin(th), True); psi *= ph


CKPT = os.path.join(os.path.expanduser("~"), "spectra20_ckpt")


def arm_data(D, dist, xe, tag):
    """Grid loop with a checkpoint every 4 grid points (the calls are short), then the refined minimum gap."""
    G = len(GRID); ck = os.path.join(CKPT, tag + ".npz"); os.makedirs(CKPT, exist_ok=True)
    E = np.zeros((G, K)); wopt = np.zeros(G); dmean = np.zeros(G); coup = np.zeros(G); pops = np.zeros((len(TIMES), G, 2)); psi = np.full((len(TIMES), SIZE), 1 / np.sqrt(SIZE), dtype=np.complex128); v0 = None; j0 = 0
    if os.path.exists(ck):
        try:
            z = np.load(ck); j0 = int(z["j"]); E = z["E"]; wopt = z["wopt"]; dmean = z["dmean"]; coup = z["coup"]; pops = z["pops"]; psi = z["psi"]; v0 = z["v0"]
        except Exception:
            j0 = 0
    for j in range(j0, G):
        s = GRID[j]; sprev = GRID[j - 1] if j > 0 else 0.0
        w, v = lowest(s, D, v0); v0 = v[:, 0]; E[j] = w; p = v[:, 0] ** 2; wopt[j] = p[xe]; dmean[j] = p @ dist
        coup[j] = abs(v[:, 1] @ (-(hx() @ v[:, 0]) + D * v[:, 0]))
        for t, T in enumerate(TIMES):
            advance(psi[t], D, sprev, s, T, SUB[T] * (2 if j == 0 else 1)); pops[t, j] = np.abs(v[:, :2].T @ psi[t]) ** 2
        if (j + 1) % 4 == 0 or j == G - 1:
            np.savez(ck + ".tmp.npz", j=j + 1, E=E, wopt=wopt, dmean=dmean, coup=coup, pops=pops, psi=psi, v0=v0); os.replace(ck + ".tmp.npz", ck)
    out = dict(E=E.tolist(), w_opt=wopt.tolist(), d_mean=dmean.tolist(), coupling=coup.tolist())
    for t, T in enumerate(TIMES):
        ps = psi[t].copy(); advance(ps, D, GRID[-1], 1.0, T, SUB[T]); pf = np.abs(ps) ** 2
        out[f"pop_T{T:g}"] = pops[t].tolist(); out[f"pown_T{T:g}"] = float(pf[D <= D.min() + 1e-9].sum()); out[f"norm_T{T:g}"] = float(pf.sum())
    gap = E[:, 1] - E[:, 0]; jm = int(np.argmin(gap))
    def f(s): return float(np.diff(lowest(s, D)[0][:2])[0])
    r = minimize_scalar(f, bounds=(GRID[max(jm - 1, 0)], min(GRID[min(jm + 1, G - 1)], 0.995)), method="bounded", options=dict(xatol=5e-4, maxiter=8)); smin, gmin = float(r.x), float(r.fun)
    if gap[jm] < gmin: smin, gmin = float(GRID[jm]), float(gap[jm])
    w, v = lowest(smin, D); cmin = float(abs(v[:, 1] @ (-(hx() @ v[:, 0]) + D * v[:, 0])))
    out.update(s_min=smin, gap_min=gmin, coupling_at_min=cmin, sens_at_min=cmin / gmin ** 2, sens_grid_max=float((coup / gap ** 2).max()), s_sens_max=float(GRID[int(np.argmax(coup / gap ** 2))]))
    return out


def work(job):
    i, arm = job; path = os.path.join(PARTS, f"k3_{i:03d}_{arm}.json")
    if os.path.exists(path): return 0
    t0 = time.time(); J = np.load(os.path.join(PD.DIR, "paper20_k3.npz"))["J"][i]; iu = np.triu_indices(N, 1); SJ = float((J[iu] ** 2).sum())
    EP = qalib.diag_energy(n, *qalib.sector_fields(J))
    if arm == "HP": D = np.sqrt(N / SJ) * EP
    else:
        C = PD.catalyst(J, int(arm[1:])); SC = float((C[iu] ** 2).sum()); D = np.sqrt(N / (SJ + SC)) * (EP + qalib.diag_energy(n, *qalib.sector_fields(C)))
    D = np.ascontiguousarray(D); xe = int(np.argmin(D)); d = qalib.hamming_to(n, xe).astype(np.int64); dist = np.minimum(d, N - d).astype(float)
    xP = int(np.argmin(EP)); a = arm_data(D, dist, xe, f"k3_{i:03d}_{arm}"); dd = bin(xe ^ xP).count("1")
    a.update(idx=i, arm=arm, displaced=bool(xe != xP), dist_HP=int(min(dd, N - dd)), classical_gap=float(np.partition(D, 1)[1] - D.min()), seconds=time.time() - t0)
    with open(path + ".tmp", "w") as fh: json.dump(a, fh)
    os.replace(path + ".tmp", path)
    try: os.remove(os.path.join(CKPT, f"k3_{i:03d}_{arm}.npz"))
    except OSError: pass
    return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--time-limit", type=float, default=150.0); ap.add_argument("--first", type=int, default=0); ap.add_argument("--last", type=int, default=30)
    ap.add_argument("--orders", default="2,4"); a = ap.parse_args(); os.makedirs(PARTS, exist_ok=True); t0 = time.time(); orders = [int(x) for x in a.orders.split(",")]
    psi = np.full(SIZE, 1 / np.sqrt(SIZE), dtype=np.complex128); qalib._xrot(psi, n, 1.0, 0.0, True)
    jobs = [(i, arm) for i in range(a.first, a.last) for arm in ["HP"] + [f"m{m}" for m in orders]]; todo = [j for j in jobs if not os.path.exists(os.path.join(PARTS, f"k3_{j[0]:03d}_{j[1]}.json"))]; done = 0
    with Pool(a.workers) as pool:
        it = pool.imap_unordered(work, todo)
        for _ in range(len(todo)):
            try: done += it.next(timeout=max(1.0, a.time_limit - (time.time() - t0)))
            except Exception as ex:
                print("stopped:", repr(ex)[:300]); pool.terminate(); break
    left = len(todo) - done; print(f"{done} parts written in {time.time() - t0:.0f} s; {left} left of {len(jobs)}" + ("  DONE" if left == 0 else ""))
