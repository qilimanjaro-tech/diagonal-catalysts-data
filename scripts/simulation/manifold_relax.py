"""Local displacement of the best state at n = 1024: the saved reference state of H_P (lowest energy found) is relaxed by
single-spin descent under H_P + lam*C^(m) (lam = 0.05 ... 1 in steps of 0.05), and the Hamming distance to the local minimum it reaches is recorded.
The ground states are not known at this size, so this is the distance to the nearest minimum of H_P + C^(m) along the descent,
not the distance between ground states. Frozen instances and saved states only; the descent is deterministic.

    python3 scripts/simulation/manifold_relax.py        # data/results_n1024/manifold_relax.csv, ref_profile_k{3,4,5}.npz (separation ratio by shell about the reference)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np, pandas as pd
import manifold_static as MS
import lib
import manifold_refs as MR

OUT = "data/results_n1024"; N = 1024; ORDERS = (2, 3, 4, 5); LAMS = tuple(np.round(np.arange(0.05, 1.0001, 0.05), 2)); NINST = 100


def one(name):
    rec = lib.load_instance(os.path.join("data/instances_n1024", name + ".npz")); J = rec["J"]
    y = MR.load_ref(name)
    EP = float(0.5 * y @ (J @ y)); rows = []; iu = np.triu_indices(N, 1); SJ = float((J[iu] ** 2).sum()); sh = MS.shells(N); fJ = J @ y; r0 = MS.separation(N, EP, SJ, float(fJ @ fJ), sh)[1:]; G = []
    for m in ORDERS:
        C = rec[f"C{m}"]; fW = fJ + C @ y; G.append(MS.separation(N, float(0.5 * y @ fW), SJ + float((C[iu] ** 2).sum()) + 2 * float((C[iu] * J[iu]).sum()), float(fW @ fW), sh)[1:] / r0)
        for lam in LAMS:
            W = J + lam * rec[f"C{m}"]; c = lib.csr(W); unstable = int((-y * (W @ y) < -1e-12).sum()); s, E, nf = lib.quench(c, y)
            d = int((s != y).sum()); rows.append(dict(name=name, k=int(name[1]), idx=int(name.split("_")[2]), m=m, lam=lam, unstable=unstable, dist=d, flips=int(nf), EP_ratio=float(0.5 * s @ (J @ s)) / EP,
                                                     gain=float((E - 0.5 * y @ (W @ y)) / abs(0.5 * y @ (W @ y)))))
    return rows, name, np.array(G)


if __name__ == "__main__":
    J0 = np.zeros((8, 8)); J0[0, 1] = J0[1, 0] = 1.0; lib.quench(lib.csr(J0), np.ones(8))
    names = [f"k{k}_N{N}_{i:03d}" for k in (3, 4, 5) for i in range(1, NINST + 1) if os.path.exists(os.path.join("data/results_sdp", "parts", f"k{k}_N{N}_{i:03d}.json")) or os.path.exists(os.path.join(MR.OUT, f"k{k}_N{N}_{i:03d}.npz"))]
    with Pool(4) as pool:
        res = list(pool.imap_unordered(one, names))
    R = pd.DataFrame([r for rows, _, _ in res for r in rows]); prof = {nm: g for _, nm, g in res}
    for k in (3, 4, 5):
        nk = [nm for nm in names if nm.startswith(f"k{k}_")]; np.savez_compressed(os.path.join(OUT, f"ref_profile_k{k}.npz"), G=np.array([prof[nm] for nm in nk]).astype(np.float32), names=np.array(nk), d=np.arange(1, N // 2), orders=np.array(ORDERS))
    R.to_csv(os.path.join(OUT, "manifold_relax.csv"), index=False); pd.set_option("display.width", 200)
    print(len(names), "instances"); print(R[R.lam.isin([0.25, 0.5, 1.0])].groupby(["k", "m", "lam"]).agg(n=("dist", "size"), unchanged=("dist", lambda v: (v == 0).mean()), unstable_spins=("unstable", "mean"), dist_mean=("dist", "mean"), dist_median=("dist", "median"), dist_max=("dist", "max"),
                                     EP_ratio=("EP_ratio", "mean")).round(3).to_string())
