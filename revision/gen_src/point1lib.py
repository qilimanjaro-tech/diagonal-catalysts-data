"""Point 1 (local fields) library: shell moments with fields, field ensembles, field-aware catalyst variants.

Problem   H_P = sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j   on n spins.
Catalyst  C   = sum_i c_i Z_i + sum_{i<j} C_ij Z_i Z_j    built from (h, J) only.
Embedded matrix M = qalib.embed(h, J): field-free on n+1 spins, ancilla = last index n, M[i, n] = h_i.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from math import comb
from numba import njit
import qalib

# ----------------------------------------------------------------------------- shell moments (Step 1)
def mu(n, d, k):
    """E[tau_1 ... tau_k] for k distinct sites, tau uniform over strings with exactly d entries -1 (n sites)."""
    return sum((-1) ** j * comb(k, j) * comb(n - k, d - j) for j in range(0, min(k, d) + 1) if n - k >= d - j >= 0) / comb(n, d)


def shell_invariants(a, W, zs):
    """The seven numbers that fix every shell mean and variance of H = a.Z + sum_{i<j} W_ij Z_i Z_j around zs."""
    a = np.zeros(len(zs)) if a is None else np.asarray(a, float)
    at = a * zs
    Wt = W * np.outer(zs, zs)
    iu = np.triu_indices(len(zs), 1)
    r = Wt.sum(1)
    return dict(A=at.sum(), B=Wt[iu].sum(), Sa=at @ at, SW=(W[iu] ** 2).sum(), R=r @ r, X=at @ r)


def shell_moments(a, W, zs):
    """Exact uniform mean and variance over each Hamming shell d = 0..n around zs (closed form)."""
    n = len(zs)
    q = shell_invariants(a, W, zs)
    A, B, Sa, SW, R, X = (q[k] for k in ("A", "B", "Sa", "SW", "R", "X"))
    mean = np.zeros(n + 1); var = np.zeros(n + 1)
    for d in range(n + 1):
        m1, m2, m3, m4 = (mu(n, d, k) if n >= k else 0.0 for k in (1, 2, 3, 4))
        mean[d] = m1 * A + m2 * B
        var[d] = ((1 - m2) * Sa + (m2 - m1 ** 2) * A ** 2
                  + (1 - 2 * m2 + m4) * SW + (m2 - m4) * R + (m4 - m2 ** 2) * B ** 2
                  + 2 * (m1 - m3) * X + 2 * (m3 - m1 * m2) * A * B)
    return mean, np.maximum(var, 0.0)


def shell_moments_brute(a, W, zs):
    n = len(zs)
    E = qalib.diag_energy(n, a, W)
    xs = int(sum(((1 - int(zs[i])) // 2) << i for i in range(n)))
    d = qalib.hamming_to(n, xs)
    mean = np.array([E[d == k].mean() for k in range(n + 1)])
    var = np.array([E[d == k].var() for k in range(n + 1)])
    return mean, var


def overlaps(mean, var):
    """ov_d = max(0, 1 - (mean_{d+1} - mean_d) / (sigma_d + sigma_{d+1})), d = 0..len-2 (no clipping above 1)."""
    s = np.sqrt(var)
    den = s[:-1] + s[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        ov = 1.0 - (mean[1:] - mean[:-1]) / den
    return np.maximum(ov, 0.0)


# ----------------------------------------------------------------------------- ensembles (Step 3)
def fields_uniform(seed, n, eta):
    """h_i ~ U[-eta, eta]; the same underlying draw for every eta (h = eta * u), rng seed + 77_000_000."""
    u = np.random.default_rng(seed + 77_000_000).uniform(-1.0, 1.0, size=n)
    return eta * u


def qubo_instance(Jm_graph, seed):
    """QUBO on the graph of Jm_graph: cost = sum_i Q_ii x_i + sum_{i<j on edges} Q_ij x_i x_j, x in {0,1}, Q ~ U[-1,1].
    Substituting x = (1 - z)/2:  J_ij = Q_ij / 4,  h_i = -Q_ii/2 - (1/4) sum_j Q_ij.  Normalised by max(|h|, |J|)."""
    n = Jm_graph.shape[0]
    rng = np.random.default_rng(seed + 88_000_000)
    iu = np.triu_indices(n, 1)
    mask = Jm_graph[iu] != 0
    q = np.zeros(len(iu[0])); q[mask] = rng.uniform(-1.0, 1.0, size=int(mask.sum()))
    Q = np.zeros((n, n)); Q[iu] = q; Q = Q + Q.T
    qd = rng.uniform(-1.0, 1.0, size=n)
    J = Q / 4.0
    h = -qd / 2.0 - Q.sum(1) / 4.0
    sc = max(np.abs(h).max(), np.abs(J).max())
    return h / sc, J / sc


def make_problem(family, n, idx, ens):
    """ens = 'eta0', 'eta0.25', 'eta0.5', 'eta1' (uniform fields) or 'qubo'. Returns seed, h, J."""
    seed, Jm = qalib.make_instance(family, n, idx)
    if ens == "qubo":
        h, J = qubo_instance(Jm, seed)
    else:
        h, J = fields_uniform(seed, n, float(ens[3:])), Jm
    return seed, h, J


# ----------------------------------------------------------------------------- fast path enumeration (numba)
@njit(cache=True)
def _paths_raw(Mat, m, forb, Ct):
    """Same sum as qalib.open_path_raw (validated against it in step1_step2_checks.py)."""
    N = Mat.shape[0]
    nb = np.zeros((N, N), dtype=np.int64); deg = np.zeros(N, dtype=np.int64)
    for i in range(N):
        for j in range(N):
            if Mat[i, j] != 0.0:
                nb[i, deg[i]] = j; deg[i] += 1
    path = np.zeros(m + 1, dtype=np.int64); ptr = np.zeros(m + 1, dtype=np.int64)
    used = np.zeros(N, dtype=np.bool_)
    g = np.zeros(m + 1); a = np.zeros(m); w = np.zeros(m + 1)
    npaths = 0
    for s0 in range(N):
        path[0] = s0; used[:] = False; used[s0] = True
        depth = 0; ptr[0] = 0
        while depth >= 0:
            if depth == m:
                if path[0] < path[m]:
                    npaths += 1
                    g[0] = 1.0
                    for k in range(m):
                        v = Mat[path[k], path[k + 1]]
                        a[k] = abs(v)
                        g[k + 1] = -np.sign(v) * g[k]
                    w[0] = a[0]; w[m] = a[m - 1]
                    for k in range(1, m):
                        w[k] = 0.5 * (a[k - 1] + a[k])
                    for x in range(m + 1):
                        for y in range(x + 2, m + 1):
                            val = -2.0 * w[x] * w[y] * g[x] * g[y]
                            Ct[path[x], path[y]] += val
                            Ct[path[y], path[x]] += val
                used[path[depth]] = False
                depth -= 1
                continue
            u = path[depth]
            advanced = False
            while ptr[depth] < deg[u]:
                v = nb[u, ptr[depth]]; ptr[depth] += 1
                if used[v]:
                    continue
                if forb[v] and depth + 1 < m:
                    continue
                path[depth + 1] = v; used[v] = True
                depth += 1; ptr[depth] = 0
                advanced = True
                break
            if not advanced:
                if depth > 0:
                    used[path[depth]] = False
                depth -= 1
    return npaths


def paths_raw(Mat, m, forbid_interior=()):
    N = Mat.shape[0]
    forb = np.zeros(N, dtype=np.bool_)
    for v in forbid_interior:
        forb[v] = True
    Ct = np.zeros((N, N))
    npaths = _paths_raw(np.ascontiguousarray(Mat, dtype=np.float64), int(m), forb, Ct)
    return Ct, npaths


# ----------------------------------------------------------------------------- catalyst variants (Step 2)
VARIANTS = ("V0", "V1", "V2", "V3")
VARIANT_NAMES = {"V0": "J-only (paper catalyst, no field term)",
                 "V1": "ancilla, all paths",
                 "V2": "ancilla as endpoint only",
                 "V3": "paper couplings + propagated field"}


def catalyst(h, J, variant, m):
    """Returns (c, C): field and coupling parts, jointly at unit peak, built from (h, J) only.

    V0  paper's C^(m) from J alone; projected orthogonal to J over pairs; c = 0.
    V1  paper's construction on the embedded matrix M (ancilla = ordinary vertex, hub).
    V2  as V1 but the ancilla may only be a path END (never interior).
    V3  coupling entries from paths that do not touch the ancilla (identical to V0's raw couplings);
        field entries from ancilla-ending paths (identical to V2's raw fields); i.e. V2 with the
        coupling contributions of ancilla-ending paths removed.  Relative scale = raw path sums (no free weight).
    V1-V3: projected orthogonal to M over all pairs of the embedded graph (fields included), then unit peak
    over fields and couplings together.
    """
    n = len(h)
    if variant == "V0":
        raw, _ = paths_raw(J, m)
        return np.zeros(n), qalib.project_normalise(raw, J)
    M = qalib.embed(h, J)
    if variant == "V1":
        raw, _ = paths_raw(M, m)
    elif variant == "V2":
        raw, _ = paths_raw(M, m, forbid_interior=[n])
    elif variant == "V3":
        raw2, _ = paths_raw(M, m, forbid_interior=[n])
        rawJ, _ = paths_raw(J, m)
        raw = np.zeros((n + 1, n + 1))
        raw[:n, :n] = rawJ
        raw[:n, n] = raw[n, :n] = raw2[:n, n]
    else:
        raise ValueError(variant)
    if not np.any(M[:n, n]):                      # no fields: ancilla isolated -> exactly the paper's catalyst
        return np.zeros(n), qalib.project_normalise(raw[:n, :n], J)
    Cp = qalib.project_normalise(raw, M)
    return Cp[:n, n].copy(), Cp[:n, :n].copy()


def catalyst_stats(h, J, c, C):
    """Density and norm of the catalyst relative to the problem."""
    n = len(h)
    iu = np.triu_indices(n, 1)
    tol = 1e-12
    nzJ = int((np.abs(J[iu]) > tol).sum()); nzC = int((np.abs(C[iu]) > tol).sum())
    new_pairs = int(((np.abs(C[iu]) > tol) & (np.abs(J[iu]) <= tol)).sum())
    nP = np.sqrt((J[iu] ** 2).sum() + (h ** 2).sum()); nC = np.sqrt((C[iu] ** 2).sum() + (c ** 2).sum())
    return dict(n_coup_prob=nzJ, n_coup_cat=nzC, n_coup_new=new_pairs, dens_ratio=nzC / max(nzJ, 1),
                n_field_cat=int((np.abs(c) > tol).sum()), frob_ratio=nC / nP,
                frob_field_frac=float((c ** 2).sum() / max(nC ** 2, 1e-300)),
                max_field=float(np.abs(c).max()), max_coup=float(np.abs(C[iu]).max()))


# ----------------------------------------------------------------------------- observables
def problem_setup(h, J):
    n = len(h)
    EP = qalib.diag_energy(n, h, J)
    E0 = EP.min()
    gs = np.flatnonzero(EP <= E0 + 1e-9)
    delta = np.full(1 << n, n, dtype=np.int16)
    for g in gs:
        delta = np.minimum(delta, qalib.hamming_to(n, g))
    return dict(n=n, EP=EP, E0=E0, gs=gs, delta=delta, ratio=EP / E0)


def observables(p, S):
    r, dl = S["ratio"], S["delta"]
    return dict(P090=p[r >= 0.90 - 1e-12].sum(), P095=p[r >= 0.95 - 1e-12].sum(), P098=p[r >= 0.98 - 1e-12].sum(),
                Pd2=p[dl <= 2].sum(), PGS=p[dl == 0].sum(), Emean=float(p @ r))
