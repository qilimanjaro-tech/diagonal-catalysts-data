"""Statics of the 20-spin instances for the combined statics figure: shell separation and ground-state distance.

Per 3-regular instance of data/instances_n20 (exact, by enumeration):
    xi[5, 11]      shell separation xi_d between shells d and d + 1, d = 0..10, about the ground state of H_P, for H_P and for
                   H_P + C^(m), m = 2..5. Shell n - d has the statistics of shell d (global flip), so xi_{n/2} = -xi_{n/2-1}.
    dist[4, 20]    Hamming distance (up to the global flip) between the ground states of H_P and of H_P + lam*C^(m), lam = 0.05 ... 1
    relax[4, 20]   the same distance to the local minimum of H_P + lam*C^(m) reached from the ground state of H_P by single-spin
                   descent (the quantity available at n = 1024, manifold_relax.py)

    python3 scripts/simulation/paper20_statics_fig.py        # data/results_n20/paper20_statics_fig_k3.npz
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np
import lib, qalib
import paper20_dyn as PD
import paper20_ramp as PR

N = 20; n = 19; ORDERS = (2, 3, 4, 5); LAMS = np.round(np.arange(0.05, 1.0001, 0.05), 2); FAM = "k3"


def xi(W, z):
    iu = np.triu_indices(N, 1); S2 = float((W[iu] ** 2).sum()); R = float(((W @ z) ** 2).sum()); E = float(0.5 * z @ W @ z); mean = []; sd = []
    for d in range(N // 2 + 2):
        m2, m4 = PR.mu(N, d); mean.append(m2 * E); sd.append(np.sqrt(max(S2 * (1 - m4) + (R - 2 * S2) * (m2 - m4) + (m4 - m2 * m2) * E * E, 0.0)))
    return np.array([(mean[d + 1] - mean[d]) / (sd[d] + sd[d + 1]) for d in range(N // 2 + 1)])


def one(i):
    J = np.load(os.path.join(PD.DIR, f"paper20_{FAM}.npz"))["J"][i]; EP = qalib.diag_energy(n, *qalib.sector_fields(J)); xP = int(np.argmin(EP)); zP = PR.state(xP)
    X = [xi(J, zP)]; D = np.zeros((len(ORDERS), len(LAMS)), int); Q = np.zeros((len(ORDERS), len(LAMS)), int)
    for mi, m in enumerate(ORDERS):
        C = PD.catalyst(J, m); EC = qalib.diag_energy(n, *qalib.sector_fields(C)); X.append(xi(J + C, zP))
        for li, lam in enumerate(LAMS):
            xe = int(np.argmin(EP + lam * EC)); d = bin(xe ^ xP).count("1"); D[mi, li] = min(d, N - d)
            s = lib.quench(lib.csr(J + lam * C), zP)[0]; q = int((s != zP).sum()); Q[mi, li] = min(q, N - q)
    return i, np.array(X), D, Q


if __name__ == "__main__":
    J0 = np.zeros((8, 8)); J0[0, 1] = J0[1, 0] = 1.0; lib.quench(lib.csr(J0), np.ones(8))
    with Pool(4) as pool:
        res = sorted(pool.imap_unordered(one, range(200)), key=lambda r: r[0])
    X = np.array([r[1] for r in res]); D = np.array([r[2] for r in res]); Q = np.array([r[3] for r in res])
    np.savez_compressed(os.path.join(PD.OUT, f"paper20_statics_fig_{FAM}.npz"), xi=X, dist=D, relax=Q, lams=LAMS, orders=np.array(ORDERS))
    g = X[:, 1:] / X[:, :1]; np.set_printoptions(linewidth=200, precision=3, suppress=True)
    print("xi(H_P), d = 0..10:", X[:, 0].mean(0)); print("ratio xi(H_P + C)/xi(H_P), d = 0..10, m = 2..5:"); print(g.mean(0))
    print("lam:", LAMS[[1, 4, 9, 14, 19]]); print("mean exact distance:"); print(D.mean(0)[:, [1, 4, 9, 14, 19]]); print("mean descent distance:"); print(Q.mean(0)[:, [1, 4, 9, 14, 19]])
    print("share displaced (exact):"); print((D > 0).mean(0)[:, [1, 4, 9, 14, 19]]); print("share where descent ends in the exact ground state:"); print((Q == D).mean(0)[:, [1, 4, 9, 14, 19]])
