"""Strength scan of the ramp to H_P + lam*C^(m) on the paper's 20-spin instances (data/instances_n20), exact state vector.

H(s) = -(1-s) sum X + s D,  D = (H_P + lam C^(m)) * sqrt(N / (S_J + lam^2 S_C)),  so ||D||_F = ||sum X||_F for every graph,
order and strength (the normalisation of strength_time_note; lam = 0 is the ramp to H_P at that norm, lam = inf the ramp to
C^(m) alone).  T = 2, 6, 10, second-order splitting, dt = 0.1.  Orders m = 2..5, lam = 0.125, 0.25, 0.5, 0.75, 1, inf.  3-regular by default.
Per instance, order, strength and T: pgs_end, p95_end (optimum of H_P + lam C, energy within 5% of it), pgs, p95 (the same
under H_P).  Per instance, order and strength: displaced, dist, penalty, and the shell overlaps ov_0..ov_9 about the
optimum of H_P + lam C (ref end) and about that of H_P (ref HP).

    python3 scripts/simulation/paper20_lam.py --workers 4 --time-limit 150      # repeat until DONE; parts in data/results_n20/lam_parts
    python3 scripts/simulation/paper20_lam.py --validate                        # kernel against paper20_dyn.evolve_s2
"""
import os, sys, time, json, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np
from numba import njit
import lib, qalib
import paper20_dyn as PD
import paper20_ramp as PR

PARTS = os.path.join(PD.OUT, "lam_parts"); N = 20; n = 19; DT = 0.1
LAMS = (0.125, 0.25, 0.5, 0.75, 1.0, float("inf"))          # inf: ramp to the catalyst alone


@njit(cache=True)
def _ramp(D, T, nst, n):
    """|psi|^2 after the second-order ramp. The diagonal phase of step k is u^k with u = exp(-i h D / nst), built by repeated
    multiplication (no trigonometric calls inside the loop); the first step carries u^(1/4)."""
    M = D.shape[0]; h = T / nst; delta = h / nst
    psi = np.full(M, 1.0 / np.sqrt(M), dtype=np.complex128); u = np.empty(M, dtype=np.complex128); w = np.ones(M, dtype=np.complex128)
    for i in range(M):
        a = delta * D[i]; u[i] = complex(np.cos(a), -np.sin(a)); psi[i] *= complex(np.cos(0.25 * a), -np.sin(0.25 * a))
    th = (1.0 - 0.5 / nst) * h; qalib._xrot(psi, n, np.cos(th), np.sin(th), True)
    for k in range(1, nst):
        for i in range(M):
            w[i] *= u[i]; psi[i] *= w[i]
        th = (1.0 - (k + 0.5) / nst) * h; qalib._xrot(psi, n, np.cos(th), np.sin(th), True)
    p = np.empty(M)
    for i in range(M):
        p[i] = psi[i].real ** 2 + psi[i].imag ** 2
    return p


def ramp(D, T):
    return _ramp(np.ascontiguousarray(D, dtype=np.float64), float(T), int(round(T / DT)), n)


def work(args):
    fam, i, m = args; path = os.path.join(PARTS, f"{fam}_{i:03d}_m{m}.json")
    if os.path.exists(path):
        return 0
    z = np.load(os.path.join(PD.DIR, f"paper20_{fam}.npz")); J = z["J"][i]; seed = int(z["seed"][i]); iu = np.triu_indices(N, 1)
    EP = np.ascontiguousarray(qalib.diag_energy(n, *qalib.sector_fields(J))); E0 = float(EP.min()); xP = int(np.argmin(EP)); zP = PR.state(xP); SJ = float((J[iu] ** 2).sum())
    base = dict(fam=fam, idx=i, seed=seed, m=m); dyn = []; sta = []
    if m == 0:
        ov, _ = PR.overlaps(J, zP); c = float(np.sqrt(N / SJ))
        sta.append(dict(**base, lam=0.0, ref="HP", displaced=False, dist=0, penalty=0.0, scale=c, ov=ov))
        for T in PD.TIMES:
            p = ramp(c * EP, T); dyn.append(dict(**base, lam=0.0, T=T, **PR.scores(p, EP, ""), **PR.scores(p, EP, "_end")))
    else:
        C = PD.catalyst(J, m); EC = qalib.diag_energy(n, *qalib.sector_fields(C)); SC = float((C[iu] ** 2).sum())
        for lam in LAMS:
            if np.isinf(lam): Et = np.ascontiguousarray(EC); W = C; c = float(np.sqrt(N / SC))
            else: Et = np.ascontiguousarray(EP + lam * EC); W = J + lam * C; c = float(np.sqrt(N / (SJ + lam * lam * SC)))
            xe = int(np.argmin(Et)); d = int(bin(xe ^ xP).count("1")); d = min(d, N - d)
            info = dict(displaced=bool(xe != xP), dist=d, penalty=float((EP[xe] - E0) / abs(E0)), scale=c)
            for ref, x in (("HP", xP), ("end", xe)):
                ov, E = PR.overlaps(W, PR.state(x)); assert abs(E - Et[x]) < 1e-8
                sta.append(dict(**base, lam=lam, ref=ref, **info, ov=ov))
            for T in PD.TIMES:
                p = ramp(c * Et, T); dyn.append(dict(**base, lam=lam, T=T, **PR.scores(p, EP, ""), **PR.scores(p, Et, "_end")))
    with open(path + ".tmp", "w") as fh:
        json.dump(dict(dyn=dyn, sta=sta), fh)
    os.replace(path + ".tmp", path)
    return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fams", default="k3"); ap.add_argument("--first", type=int, default=0); ap.add_argument("--last", type=int, default=200); ap.add_argument("--orders", default="0,4,3,2,5")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--time-limit", type=float, default=150.0); ap.add_argument("--validate", action="store_true")
    a = ap.parse_args(); os.makedirs(PARTS, exist_ok=True); t0 = time.time()
    ramp(np.zeros(1 << n), 0.2)
    if a.validate:
        S = PD.setup("k4", 1); EC = qalib.diag_energy(n, *qalib.sector_fields(PD.catalyst(S["J"], 3))); D = 1.3 * (S["EP"] + 0.75 * EC); D = np.ascontiguousarray(D)
        for T in PD.TIMES:
            t1 = time.time(); p = ramp(D, T); t2 = time.time(); q = np.abs(PD.evolve_s2(D, D, 0.0, T, DT)) ** 2; t3 = time.time()
            print(f"T={T:g}: max |dp| = {np.abs(p - q).max():.2e}, norm-1 = {p.sum() - 1:.1e}, {1000 * (t2 - t1) / round(T / DT):.1f} ms/step (reference {1000 * (t3 - t2) / round(T / DT):.1f})")
        sys.exit()
    jobs = [(f, i, m) for i in range(a.first, a.last) for m in [int(x) for x in a.orders.split(",")] for f in a.fams.split(",")]
    todo = [j for j in jobs if not os.path.exists(os.path.join(PARTS, f"{j[0]}_{j[1]:03d}_m{j[2]}.json"))]; done = 0
    with Pool(a.workers) as pool:
        it = pool.imap_unordered(work, todo)
        for _ in range(len(todo)):
            try:
                done += it.next(timeout=max(1.0, a.time_limit - (time.time() - t0)))
            except Exception:
                pool.terminate(); break
    left = len(todo) - done
    print(f"{done} parts written in {time.time() - t0:.0f} s; {left} left of {len(jobs)}" + ("  DONE" if left == 0 else ""))
