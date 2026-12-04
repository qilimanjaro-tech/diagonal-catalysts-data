"""Static test of catalyst variants at 64, 256 and 1024 spins about the saved reference states. Frozen instances only.

Every variant is  C = -sum_l coef_l * D^alpha V_l^theta D^alpha, projected orthogonal to J, with
    V_l^theta[i,j] = sum over self-avoiding paths of l edges from i to j of  prod_bonds (-sgn J) |J|^theta     (a vote on z_i z_j)
    D = diag(1/F_i),  F_i = sum_j |J_ij|                                                                       (row rebalancing)
theta = 1, alpha = 0, l = 2 is the paper's order-2 catalyst. The paper's C2..C5 are read from the instance files.
Since everything needed is linear or quadratic in the blocks, this script stores per instance the sufficient statistics of the
blocks (energies at the reference, Gram matrix, overlaps with J, first and second moments of the local fields); variants_summary.py
combines them into any length profile. At 1024 spins and idx <= 6 it also re-visits the local minima of minima_sample.py (same
seeds) and stores the block energies there, for the survival measure.

Inputs: data/instances_n1024/*.npz, data/results_sdp/parts/*.json (state_ref).  Output: data/results_variants/parts/<name>.json

    python3 scripts/simulation/variants_static.py --workers 4 --time-limit 150      # repeat until "0 left"
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse, glob, json, time
from multiprocessing import Pool
import numpy as np
from numba import njit
import lib

OUT = "data/results_variants"
THETAS = (0.0, 0.5, 1.0)
ALPHAS = (0.0, 0.5, 1.0)
LS = (2, 3, 4, 5)
SWEEPS = (0, 1, 2, 4, 8, 16, 40, 100, 300, 1000, 3000)      # as in minima_sample.py
DEADLINE = [None]


def unpack(h, N):
    return 1.0 - 2.0 * np.unpackbits(np.frombuffer(bytes.fromhex(h), np.uint8))[:N]


@njit(cache=True)
def _votes(nb, sg, lg, theta, K, counts):
    """K[l-2,i,j] += prod(-sgn J) * prod |J|^theta over self-avoiding paths of l = 2..L edges (each path once, written symmetric)."""
    N, kd = nb.shape
    L = K.shape[0] + 1
    path = np.zeros(L + 1, np.int64); ptr = np.zeros(L + 1, np.int64); used = np.zeros(N, np.bool_)
    sign = np.ones(L + 1); logm = np.zeros(L + 1)
    for s0 in range(N):
        path[0] = s0; used[s0] = True; depth = 0; ptr[0] = 0
        while depth >= 0:
            u = path[depth]; adv = False
            if depth < L:
                while ptr[depth] < kd:
                    q = ptr[depth]; ptr[depth] += 1
                    v = nb[u, q]
                    if v < 0 or used[v]:
                        continue
                    sign[depth + 1] = sign[depth] * sg[u, q]; logm[depth + 1] = logm[depth] + lg[u, q]
                    depth += 1; path[depth] = v; used[v] = True; ptr[depth] = 0; adv = True
                    if depth >= 2 and s0 < v:
                        val = sign[depth] * np.exp(theta * logm[depth])
                        K[depth - 2, s0, v] += val; K[depth - 2, v, s0] += val
                        counts[depth - 2] += 1
                    break
            if not adv:
                used[path[depth]] = False; depth -= 1


def neighbours(J):
    N = J.shape[0]
    deg = (J != 0).sum(1); kd = int(deg.max())
    nb = -np.ones((N, kd), np.int64); sg = np.zeros((N, kd)); lg = np.zeros((N, kd))
    for i in range(N):
        js = np.flatnonzero(J[i])
        nb[i, :len(js)] = js; sg[i, :len(js)] = -np.sign(J[i, js]); lg[i, :len(js)] = np.log(np.abs(J[i, js]))
    return nb, sg, lg


def block_stats(blocks, J, z, f):
    """blocks: list of symmetric zero-diagonal catalyst blocks. Returns the statistics that fix every metric of a linear combination."""
    n = len(z); B = len(blocks)
    phi = np.array([-z * (C @ z) for C in blocks])                     # local fields of each block at the reference
    X = np.vstack([f[None, :], phi])
    return dict(E=[float(-0.5 * p.sum()) for p in phi],
                G=[[float(0.5 * (blocks[a] * blocks[b]).sum()) for b in range(B)] for a in range(B)],
                bJ=[float(0.5 * (C * J).sum()) for C in blocks],
                mean=X.mean(1).tolist(), M2=(X @ X.T / n).tolist(),
                peak=[float(np.abs(C).max()) for C in blocks], nnz=[int(np.count_nonzero(C) // 2) for C in blocks])


def one(name):
    dest = os.path.join(OUT, "parts", name + ".json")
    if os.path.exists(dest):
        return name, 0.0
    if DEADLINE[0] is not None and time.time() > DEADLINE[0]:
        return name, -1.0
    t0 = time.time()
    fam, NN, idx = name.split("_"); N = int(NN[1:]); idx = int(idx)
    with open(os.path.join("data/results_sdp", "parts", name + ".json")) as fh:
        ref = json.load(fh)["instance"]
    rec = lib.load_instance(os.path.join("data/instances_n1024", name + ".npz")); J = rec["J"]
    z = unpack(ref["state_ref"], N)
    f = -z * (J @ z); EP = float(-0.5 * f.sum())
    if abs(EP - ref["E_sa"]) > 1e-8 * abs(EP):
        raise ArithmeticError(f"{name}: saved reference state does not reproduce its energy")
    iu = np.triu_indices(N, 1); jv = J[iu]; SJ = float(jv @ jv)
    Fi = np.abs(J).sum(1)
    out = dict(name=name, family=fam, k=int(fam[1]), N=N, idx=idx, EP=EP, SJ=SJ, fbar=float(f.mean()), Vff=float(f.var()), fmin=float(f.min()))
    # bond satisfaction against |J| (ten bins) at the reference
    r, c = np.nonzero(np.triu(J, 1)); mag = np.abs(J[r, c]); tau = -np.sign(J[r, c]) * z[r] * z[c]
    b = np.minimum((mag * 10).astype(int), 9)
    out["bond_n"] = np.bincount(b, minlength=10).tolist(); out["bond_sat"] = np.bincount(b, weights=(tau > 0).astype(float), minlength=10).tolist()
    out["tau_mean"] = float(tau.mean()); out["e1"] = float((mag * tau).mean())
    # minima for the survival measure
    minima = []
    if N == 1024 and idx <= 6:
        cs = lib.csr(J); F = lib.tscale(cs, N)
        for sw in SWEEPS:
            for seed in range(3):
                if sw == 0:
                    rng = np.random.default_rng(1000 * seed + N); s = lib.quench(cs, rng.choice([-1.0, 1.0], N))[0]
                else:
                    s = lib.sa(cs[0], cs[1], cs[2], N, sw, 2.0 * F, 0.03 * F, 77000 + 1000 * sw + seed)[0]
                minima.append((sw, seed, s))
        out["minima"] = dict(sweeps=[m[0] for m in minima], seed=[m[1] for m in minima], EP=[float(0.5 * m[2] @ (J @ m[2])) for m in minima])
    # paper catalysts
    paper = [rec[f"C{m}"] for m in lib.ORDERS]
    out["paper"] = block_stats(paper, J, z, f)
    if minima:
        out["minima"]["paper"] = [[float(0.5 * s @ (C @ s)) for C in paper] for _, _, s in minima]
    # vote blocks
    nb, sg, lg = neighbours(J)
    out["blocks"] = {}
    for theta in THETAS:
        K = np.zeros((len(LS), N, N)); counts = np.zeros(len(LS), np.int64)
        _votes(nb, sg, lg, theta, K, counts)
        if theta == 1.0:                                              # the l = 2 block is the paper's order-2 catalyst before projection
            c2 = -K[0][iu]; c2 = c2 - (c2 @ jv) / SJ * jv; p2 = rec["C2"][iu]
            out["check_C2_cosine"] = float((c2 @ p2) / np.sqrt((c2 @ c2) * (p2 @ p2)))
        out["npaths"] = counts.tolist()
        for alpha in ALPHAS:
            d = Fi ** (-alpha)
            blocks = [-(K[i] * d[:, None]) * d[None, :] for i in range(len(LS))]
            key = f"t{theta:g}_a{alpha:g}"
            out["blocks"][key] = block_stats(blocks, J, z, f)
            if minima:
                out["minima"][key] = [[float(0.5 * s @ (C @ s)) for C in blocks] for _, _, s in minima]
    out["seconds"] = time.time() - t0
    tmp = dest + ".part"
    with open(tmp, "w") as fh:
        json.dump(out, fh)
    os.replace(tmp, dest)
    return name, out["seconds"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=4); p.add_argument("--time-limit", type=float, default=None)
    p.add_argument("--only", default=None, help="substring filter on instance names")
    a = p.parse_args()
    os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
    names = sorted(os.path.basename(x)[:-5] for x in glob.glob(os.path.join("data/results_sdp", "parts", "*.json")))
    names = [x for x in names if not os.path.exists(os.path.join(OUT, "parts", x + ".json")) and (a.only is None or a.only in x)]
    names.sort(key=lambda x: int(x.split("_")[1][1:]))               # small sizes first
    if a.time_limit:
        DEADLINE[0] = time.time() + a.time_limit
    J = np.zeros((6, 6)); J[0, 1] = J[1, 0] = J[1, 2] = J[2, 1] = 1.0   # compile
    nb, sg, lg = neighbours(J + np.eye(6) * 0); K = np.zeros((4, 6, 6)); _votes(nb, sg, np.zeros_like(sg), 1.0, K, np.zeros(4, np.int64))
    cs = lib.csr(J); lib.sa(cs[0], cs[1], cs[2], 6, 2, 1.0, 0.1, 1); lib.quench(cs, np.ones(6))
    done = skipped = 0
    with Pool(a.workers) as pool:
        for name, sec in pool.imap_unordered(one, names, chunksize=1):
            if sec < 0: skipped += 1
            else: done += 1
    print(f"{done} done, {skipped} left", flush=True)
