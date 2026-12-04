"""Linear ramp to H_P + C^(m) on the paper's 20-spin instances, scored against the optimum of the endpoint, with the statics
of the same landscapes (exact, frozen instances of data/instances_n20).

H(s) = -(1-s) sum X + s D,  s = t/T,  T = 2, 6, 10, second-order splitting with dt = 0.1 (paper20_dyn.evolve_s2).
Arms per instance:
    bare      D = H_P
    cat       D = H_P + C^(m), m = 2..5 (unit-peak catalyst, strength 1)
    matched   D = c_m H_P with c_m = ||J + C^(m)||_F / ||J||_F: same landscape as bare, same coupling norm as cat
Scores: pgs_end, p95_end (optimum of D, energy within 5% of it), pgs, p95 (the same under H_P), rho_mean_end.
Statics per instance and order: displaced (the optimum of H_P + C is not that of H_P), dist (spin flips between them),
penalty = [E_P(z_end) - E_0]/|E_0|, gamma = C(z*)/H_P(z*), S_C/S_J, couplers, and the adjacent-shell overlaps
ov_d = max[0, 1 - (mean_{d+1} - mean_d)/(sd_d + sd_{d+1})], d = 0..9 (Theorem 1), for H_P about its optimum (m = 0) and for
H_P + C about the optimum of H_P (ref HP) and about its own optimum (ref end).

    python3 scripts/simulation/paper20_ramp.py --workers 4 --time-limit 150      # repeat until DONE
"""
import os, sys, time, json, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np
import lib, qalib
import paper20_dyn as PD

OUT = "data/results_n20"; PARTS = os.path.join(OUT, "ramp_parts"); N = 20; n = 19; DT = 0.1


def mu(N, d):
    t = (N - 2 * d) ** 2
    return (t - N) / (N * (N - 1)), (t * t - (6 * N - 8) * t + 3 * N * N - 6 * N) / (N * (N - 1) * (N - 2) * (N - 3))


def overlaps(W, z):
    iu = np.triu_indices(N, 1); S2 = float((W[iu] ** 2).sum()); R = float(((W @ z) ** 2).sum()); E = float(0.5 * z @ W @ z); mean = []; sd = []
    for d in range(N // 2 + 1):
        m2, m4 = mu(N, d); mean.append(m2 * E); sd.append(np.sqrt(max(S2 * (1 - m4) + (R - 2 * S2) * (m2 - m4) + (m4 - m2 * m2) * E * E, 0.0)))
    return [max(0.0, 1 - (mean[d + 1] - mean[d]) / (sd[d] + sd[d + 1])) for d in range(N // 2)], E


def state(x):
    return np.append(qalib.spins_of(n, x), 1).astype(float)


def scores(p, E, tag):
    E0 = E.min(); r = E / E0
    return {"pgs" + tag: float(p[E <= E0 + 1e-9].sum()), "p95" + tag: float(p[r >= 0.95 - 1e-12].sum()), "rho_mean" + tag: float(p @ r)}


def work(args):
    fam, i = args; path = os.path.join(PARTS, f"{fam}_{i:03d}.json")
    if os.path.exists(path):
        return 0
    z = np.load(os.path.join(PD.DIR, f"paper20_{fam}.npz")); J = z["J"][i]; seed = int(z["seed"][i]); iu = np.triu_indices(N, 1)
    EP = np.ascontiguousarray(qalib.diag_energy(n, *qalib.sector_fields(J))); E0 = float(EP.min()); xP = int(np.argmin(EP)); zP = state(xP)
    SJ = float((J[iu] ** 2).sum()); base = dict(fam=fam, idx=i, seed=seed); dyn = []; sta = []
    ov, E = overlaps(J, zP); assert abs(E - E0) < 1e-9
    sta.append(dict(**base, m=0, ref="HP", displaced=False, dist=0, penalty=0.0, gamma=0.0, SC_over_SJ=0.0, couplers=int(np.count_nonzero(J[iu])), ov=ov))
    for T in PD.TIMES:
        p = np.abs(PD.evolve_s2(EP, EP, 0.0, T, DT)) ** 2
        dyn.append(dict(**base, m=0, arm="bare", scale=1.0, T=T, **scores(p, EP, ""), **scores(p, EP, "_end")))
    for m in (2, 3, 4, 5):
        C = qalib.open_path(J, m); EC = qalib.diag_energy(n, *qalib.sector_fields(C)); Et = np.ascontiguousarray(EP + EC)
        xe = int(np.argmin(Et)); d = int(bin(xe ^ xP).count("1")); d = min(d, N - d); SC = float((C[iu] ** 2).sum()); c = float(np.sqrt(1.0 + SC / SJ))
        info = dict(displaced=bool(xe != xP), dist=d, penalty=float((EP[xe] - E0) / abs(E0)), gamma=float(EC[xP] / E0), SC_over_SJ=SC / SJ,
                    couplers=int(np.count_nonzero(np.abs(C[iu]) > 1e-12)))
        for ref, x in (("HP", xP), ("end", xe)):
            ov, E = overlaps(J + C, state(x)); assert abs(E - Et[x]) < 1e-8
            sta.append(dict(**base, m=m, ref=ref, **info, ov=ov))
        for T in PD.TIMES:
            p = np.abs(PD.evolve_s2(Et, Et, 0.0, T, DT)) ** 2
            dyn.append(dict(**base, m=m, arm="cat", scale=1.0, T=T, **scores(p, EP, ""), **scores(p, Et, "_end")))
            cE = np.ascontiguousarray(c * EP); p = np.abs(PD.evolve_s2(cE, cE, 0.0, T, DT)) ** 2
            dyn.append(dict(**base, m=m, arm="matched", scale=c, T=T, **scores(p, EP, ""), **scores(p, EP, "_end")))
    with open(path + ".tmp", "w") as fh:
        json.dump(dict(dyn=dyn, sta=sta), fh)
    os.replace(path + ".tmp", path)
    return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fams", default="k3,k4,k5"); ap.add_argument("--first", type=int, default=0); ap.add_argument("--last", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--time-limit", type=float, default=150.0)
    a = ap.parse_args(); os.makedirs(PARTS, exist_ok=True); t0 = time.time()
    psi = np.full(1 << n, 1.0 / np.sqrt(1 << n), dtype=np.complex128); qalib._xrot(psi, n, 1.0, 0.0, True); qalib._phase(psi, psi.real.copy(), psi.real.copy(), 0.0, 0.0)
    jobs = [(f, i) for i in range(a.first, a.last) for f in a.fams.split(",")]
    todo = [j for j in jobs if not os.path.exists(os.path.join(PARTS, f"{j[0]}_{j[1]:03d}.json"))]; done = 0
    with Pool(a.workers) as pool:
        it = pool.imap_unordered(work, todo)
        for _ in range(len(todo)):
            try:
                done += it.next(timeout=max(1.0, a.time_limit - (time.time() - t0)))
            except Exception:
                pool.terminate(); break
    left = len(todo) - done
    print(f"{done} parts written in {time.time() - t0:.0f} s; {left} left of {len(jobs)}" + ("  DONE" if left == 0 else ""))
