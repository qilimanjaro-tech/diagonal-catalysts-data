"""Funnel toward the low-energy manifold at n = 1024: shell separation of H_P + C^(m) relative to H_P about many low-energy
states of H_P instead of the single best one. Frozen instances (data/instances_n1024/*.npz, J and unit-peak C2..C5); the seeds below only
choose which local minima are visited, and the visited states are saved.

Centers per instance: the saved reference state (data/results_sdp) and local minima of H_P reached by simulated annealing with
0, 16, 100, 300, 1000, 3000 sweeps (8 seeds each; 0 = descent from a random state), so that their energies span E/E_best from
about 0.82 to 0.99.  About each center y and for each order m (Theorem 1, exact, strength 1):
    ratio = E_P(y)/E_best, gamma = C(y)/E_P(y), gain_inner / gain_outer = mean of r_d(H_P + C)/r_d(H_P) over 1 <= d < 0.2 n and
    0.35 n < d < n/2, gain_far = (1 + gamma)/sqrt(1 + S_C/S_J), cross = smallest d/n from which every shell is better separated.

    python3 scripts/simulation/manifold_static.py --workers 4 --time-limit 150        # repeat until DONE; data/results_n1024/parts, data/results_n1024/states
"""
import os, time, json, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np
import lib
import variants_static as V

OUT = "data/results_n1024"; SWEEPS = (0, 16, 100, 300, 1000, 3000); NSEED = 8; ORDERS = (2, 3, 4, 5)


def shells(n):
    d = np.arange(n // 2 + 1, dtype=float); D = n * (n - 1.0) * (n - 2) * (n - 3); t = (n - 2 * d) ** 2
    m2 = (t - n) / (n * (n - 1.0)); m4 = (t * t - (6 * n - 8) * t + 3 * n * n - 6 * n) / D
    return 16 * d * (d - 1) * (n - d) * (n - d - 1) / D, 4 * d * (n - d) * (t - n + 2) / D, m4 - m2 * m2, m2


def separation(n, E, S2, R, sh):
    """r_d, d = 0 .. n/2 - 1, of a coupling matrix with energy E at the center, sum of squared couplings S2 and
    R = sum_i (local field)^2 at the center."""
    a, b, c, m2 = sh; sd = np.sqrt(np.maximum(a * S2 + b * R + c * E * E, 0.0))
    return (m2[1:] - m2[:-1]) * E / (sd[:-1] + sd[1:])


def one(name):
    dest = os.path.join(OUT, "parts", name + ".json")
    if os.path.exists(dest):
        return 0
    fam, NN, idx = name.split("_"); N = int(NN[1:]); idx = int(idx)
    with open(os.path.join("data/results_sdp", "parts", name + ".json")) as fh:
        ref = json.load(fh)["instance"]
    rec = lib.load_instance(os.path.join("data/instances_n1024", name + ".npz")); J = rec["J"]; c = lib.csr(J); F = lib.tscale(c, N); iu = np.triu_indices(N, 1)
    SJ = float((J[iu] ** 2).sum()); SC = {m: float((rec[f"C{m}"][iu] ** 2).sum()) for m in ORDERS}; SJC = {m: float((rec[f"C{m}"][iu] * J[iu]).sum()) for m in ORDERS}
    zref = V.unpack(ref["state_ref"], N).astype(float); cen = [("ref", -1, -1, zref)]
    for sw in SWEEPS:
        for seed in range(NSEED):
            if sw == 0:
                rng = np.random.default_rng(910000 + 1000 * idx + seed); s = lib.quench(c, rng.choice([-1.0, 1.0], N))[0]
            else:
                s = lib.sa(c[0], c[1], c[2], N, sw, 2.0 * F, 0.03 * F, 910000 + 1000 * sw + seed)[0]
            cen.append(("sa", sw, seed, s))
    EPs = [float(0.5 * y @ (J @ y)) for _, _, _, y in cen]; Ebest = min(EPs); sh = shells(N); d = np.arange(1, N // 2); inner = d < 0.2 * N; outer = d > 0.35 * N; rows = []
    for (tag, sw, seed, y), EP in zip(cen, EPs):
        fJ = J @ y; r0 = separation(N, EP, SJ, float(fJ @ fJ), sh)[1:]; h = int((y != zref).sum()); h = min(h, N - h)
        for m in ORDERS:
            C = rec[f"C{m}"]; fC = C @ y; EC = float(0.5 * y @ fC); fW = fJ + fC
            r1 = separation(N, EP + EC, SJ + SC[m] + 2 * SJC[m], float(fW @ fW), sh)[1:]; g = r1 / r0; worse = np.flatnonzero(g < 1.0)
            rows.append(dict(name=name, k=int(fam[1]), N=N, idx=idx, tag=tag, sweeps=sw, seed=seed, m=m, EP=EP, ratio=EP / Ebest, dist_ref=h, gamma=EC / EP, gain_inner=float(g[inner].mean()),
                             gain_outer=float(g[outer].mean()), gain_first=float(g[0]), gain_far=float((1 + EC / EP) / np.sqrt(1 + SC[m] / SJ)), cross=float((worse.max() + 2) / N if len(worse) else 1.0 / N),
                             stable=bool((-y * fJ).min() >= -1e-9)))
    os.makedirs(os.path.join(OUT, "states"), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "states", name + ".tmp.npz"), states=np.packbits(np.array([y > 0 for _, _, _, y in cen]), axis=1), tag=np.array([t for t, _, _, _ in cen]),
                        sweeps=np.array([s for _, s, _, _ in cen]), seed=np.array([s for _, _, s, _ in cen]), EP=np.array(EPs), N=N)
    os.replace(os.path.join(OUT, "states", name + ".tmp.npz"), os.path.join(OUT, "states", name + ".npz"))
    with open(dest + ".tmp", "w") as fh:
        json.dump(rows, fh)
    os.replace(dest + ".tmp", dest)
    return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--first", type=int, default=1); ap.add_argument("--last", type=int, default=50); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--time-limit", type=float, default=150.0)
    a = ap.parse_args(); os.makedirs(os.path.join(OUT, "parts"), exist_ok=True); t0 = time.time()
    J0 = np.zeros((8, 8)); J0[0, 1] = J0[1, 0] = 1.0; c0 = lib.csr(J0); lib.sa(c0[0], c0[1], c0[2], 8, 2, 1.0, 0.1, 1); lib.quench(c0, np.ones(8))
    jobs = [f"k{k}_N1024_{i:03d}" for i in range(a.first, a.last + 1) for k in (3, 4, 5)]
    todo = [j for j in jobs if not os.path.exists(os.path.join(OUT, "parts", j + ".json"))]; done = 0
    with Pool(a.workers) as pool:
        it = pool.imap_unordered(one, todo)
        for _ in range(len(todo)):
            try:
                done += it.next(timeout=max(1.0, a.time_limit - (time.time() - t0)))
            except Exception as e:
                print("stopped:", repr(e)[:200]); pool.terminate(); break
    left = len(todo) - done
    print(f"{done} parts written in {time.time() - t0:.0f} s; {left} left of {len(jobs)}" + ("  DONE" if left == 0 else ""))
