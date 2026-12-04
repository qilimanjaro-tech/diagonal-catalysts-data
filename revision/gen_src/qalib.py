"""Shared library for the referee-response study of arXiv:2607.14063 (diagonal open-path catalysts).

Conventions (paper):  H(s) = -(1-s) sum_i X_i + s H_P + s(1-s) C,   s = t/T,
  H_P = sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j,  couplings J ~ U[-1,1] peak-normalised to max|J| = 1.
Configurations are integers x in [0, 2^n); spin i is z_i = 1 - 2*bit_i(x).

Two state spaces, one propagator:
  * full space of n spins (fields allowed):                      anneal(..., flipall=False)
  * even (Z2) sector of N = n+1 field-free spins, last spin +1:  anneal(..., flipall=True)
    The last spin's X acts as "flip all n stored bits".  A field-free N-spin problem with matrix W is
    stored as n = N-1 spins with fields h_i = W[i, N-1] and couplings W[:n, :n]   (see sector_fields).
    Equivalently: an n-spin problem with fields, embedded with a PHYSICAL ancilla (spin index n), is the
    flipall=True anneal of the same diagonal energies.

All heavy loops are single-threaded numba.  Memory at n = 20: 16 MB per state vector, 8 MB per energy array.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from numba import njit

# ----------------------------------------------------------------------------- instances
FAMILIES = {"k3": dict(k=3, m=4, base=3_000_000), "k4": dict(k=4, m=3, base=4_000_000),
            "k5": dict(k=5, m=2, base=5_000_000), "sk": dict(k=None, m=2, base=9_000_000)}
# m = path order used in the paper for that family ("sk" = complete graph with U[-1,1] couplings).


def random_regular(N, k, rng):
    while True:
        stubs = np.repeat(np.arange(N), k)
        rng.shuffle(stubs)
        pairs = stubs.reshape(-1, 2)
        if np.any(pairs[:, 0] == pairs[:, 1]):
            continue
        es = {(int(min(a, b)), int(max(a, b))) for a, b in pairs}
        if len(es) == len(pairs):
            return sorted(es)


def make_instance(family, N, idx):
    """Field-free instance of the paper's ensemble definition (same generator and seeds as conn_common.py).
    Returns seed, Jm (N x N symmetric, zero diagonal, max|J| = 1)."""
    f = FAMILIES[family]
    seed = f["base"] + 1000 * N + idx
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(N) for j in range(i + 1, N)] if f["k"] is None else random_regular(N, f["k"], rng)
    J = rng.uniform(-1.0, 1.0, size=len(edges))
    J = J / np.max(np.abs(J))
    Jm = np.zeros((N, N))
    for (i, j), v in zip(edges, J):
        Jm[i, j] = Jm[j, i] = v
    return seed, Jm


# ----------------------------------------------------------------------------- paper catalyst
def project_normalise(Ct, Jm):
    """Project orthogonal to J (inner product over pairs i<j) and normalise to unit peak |coupling|."""
    iu = np.triu_indices(Jm.shape[0], 1)
    c, j = Ct[iu], Jm[iu]
    c = c - (c @ j) / (j @ j) * j
    c = c / np.max(np.abs(c))
    C = np.zeros_like(Jm, dtype=float)
    C[iu] = c
    return C + C.T


def open_path_raw(Jm, m, forbid_interior=()):
    """Unprojected open-path catalyst C~^(m) of Eq. (14): all m-edge self-avoiding paths on the graph of
    nonzero J, sign propagation g, endpoint/interior weights w, pairs adjacent on the path excluded.
    forbid_interior: vertices that may appear only as path endpoints (used for ancilla-endpoint variants)."""
    N = Jm.shape[0]
    adj = [np.nonzero(Jm[i])[0].tolist() for i in range(N)]
    forb = set(forbid_interior)
    Ct = np.zeros((N, N))
    path = [0] * (m + 1)

    def accumulate():
        g = np.empty(m + 1); g[0] = 1.0
        a = np.abs([Jm[path[k], path[k + 1]] for k in range(m)])
        for k in range(m):
            g[k + 1] = -np.sign(Jm[path[k], path[k + 1]]) * g[k]
        w = np.empty(m + 1)
        w[0], w[m] = a[0], a[m - 1]
        for k in range(1, m):
            w[k] = 0.5 * (a[k - 1] + a[k])
        for x in range(m + 1):
            for y in range(x + 2, m + 1):
                v = -2.0 * w[x] * w[y] * g[x] * g[y]
                Ct[path[x], path[y]] += v
                Ct[path[y], path[x]] += v

    def dfs(depth, used):
        if depth == m:
            if path[0] < path[m]:
                accumulate()
            return
        for v in adj[path[depth]]:
            if v not in used and not (v in forb and depth + 1 < m):
                path[depth + 1] = v
                used.add(v)
                dfs(depth + 1, used)
                used.discard(v)

    for s0 in range(N):
        path[0] = s0
        dfs(0, {s0})
    return Ct


def open_path(Jm, m):
    """The paper's C^(m): projected orthogonal to J, unit peak."""
    return project_normalise(open_path_raw(Jm, m), Jm)


# ----------------------------------------------------------------------------- diagonal energies
def diag_energy(n, h, W):
    """E(x) = sum_i h_i z_i + sum_{i<j} W_ij z_i z_j for all 2^n configurations (h may be None)."""
    D = 1 << n
    x = np.arange(D, dtype=np.int64)
    z = [(1 - 2 * ((x >> i) & 1)).astype(np.int8) for i in range(n)]
    E = np.zeros(D)
    if h is not None:
        for i in range(n):
            if h[i] != 0.0:
                E += h[i] * z[i]
    for i in range(n):
        for j in range(i + 1, n):
            if W[i, j] != 0.0:
                E += W[i, j] * (z[i] * z[j])
    return E


def sector_fields(Wfull):
    """Field-free N-spin matrix -> (h, W) on n = N-1 spins with the last spin fixed to +1."""
    return Wfull[:-1, -1].copy(), Wfull[:-1, :-1].copy()


def embed(h, W):
    """n-spin problem with fields -> field-free (n+1)-spin matrix; the ancilla is the LAST spin (index n)."""
    n = len(h)
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = W
    M[:n, n] = M[n, :n] = h
    return M


def hamming_to(n, xstar):
    """Hamming distance of every configuration to configuration integer xstar (n stored bits)."""
    x = np.arange(1 << n, dtype=np.int64) ^ int(xstar)
    d = np.zeros(1 << n, dtype=np.int16)
    for i in range(n):
        d += ((x >> i) & 1).astype(np.int16)
    return d


def spins_of(n, x):
    return 1 - 2 * ((int(x) >> np.arange(n)) & 1)


# ----------------------------------------------------------------------------- propagator
BLOCK_BITS = 13


@njit(cache=True)
def _phase(psi, EP, EC, a, b):
    for i in range(psi.shape[0]):
        th = -(a * EP[i] + b * EC[i])
        psi[i] *= complex(np.cos(th), np.sin(th))


@njit(cache=True)
def _xrot(psi, n, c, sn, flipall):
    """psi <- prod_k exp(i theta X_k) psi over the n stored bits (+ the flip-all term if flipall)."""
    D = psi.shape[0]; si = 1j * sn
    nb = min(n, BLOCK_BITS); BL = 1 << nb
    for base in range(0, D, BL):
        for k in range(nb):
            st = 1 << k
            for g in range(base, base + BL, 2 * st):
                for j in range(g, g + st):
                    x = psi[j]; y = psi[j + st]
                    psi[j] = c * x + si * y; psi[j + st] = si * x + c * y
    for k in range(nb, n):
        st = 1 << k
        for g in range(0, D, 2 * st):
            for j in range(g, g + st):
                x = psi[j]; y = psi[j + st]
                psi[j] = c * x + si * y; psi[j + st] = si * x + c * y
    if flipall:
        for j in range(D // 2):
            x = psi[j]; y = psi[D - 1 - j]
            psi[j] = c * x + si * y; psi[D - 1 - j] = si * x + c * y


@njit(cache=True)
def _hist(psi, labels, K, out):
    out[:] = 0.0
    for l in range(labels.shape[0]):
        for i in range(psi.shape[0]):
            out[l, labels[l, i]] += psi[i].real ** 2 + psi[i].imag ** 2


@njit(cache=True)
def _anneal(n, EP, EC, lam, T, nsteps, flipall, rec_steps, labels, K, rec, snap_steps, snaps):
    D = 1 << n
    psi = np.full(D, 1.0 / np.sqrt(D), dtype=np.complex128)
    h = T / nsteps
    r = 0; q = 0
    tmp = np.zeros((labels.shape[0], K))
    for j in range(nsteps):
        s = (j + 0.5) / nsteps
        _phase(psi, EP, EC, 0.5 * h * s, 0.5 * h * lam * s * (1 - s))
        th = (1.0 - s) * h
        _xrot(psi, n, np.cos(th), np.sin(th), flipall)
        _phase(psi, EP, EC, 0.5 * h * s, 0.5 * h * lam * s * (1 - s))
        if r < rec_steps.shape[0] and rec_steps[r] == j + 1:
            _hist(psi, labels, K, tmp)
            rec[r] = tmp
            r += 1
        if q < snap_steps.shape[0] and snap_steps[q] == j + 1:
            snaps[q] = psi
            q += 1
    return psi


def anneal(n, EP, EC, T, dt=0.05, flipall=False, lam=1.0, labels=None, K=0, rec_s=None, snap_s=None):
    """Second-order Trotter anneal of H(s) = -(1-s) sum X + s EP + lam s(1-s) EC, s = t/T.

    EC=None -> uncatalysed.  Reinforced control: EC = EP.
    labels : int array (L, 2^n) of class labels in [0, K); with rec_s (array of s values) the class
             populations at those s are returned as rec[len(rec_s), L, K].
    snap_s : s values at which the full state is stored (returned as complex array [len(snap_s), 2^n]).
    Returns (psi_final, rec, snaps); rec_s / snap_s are rounded to the step grid (use multiples of 1/nsteps).
    """
    nsteps = max(4, int(np.ceil(T / dt)))
    if rec_s is not None or snap_s is not None:
        nsteps = int(np.ceil(nsteps / 100.0)) * 100                 # s = 0.01 k lies on a step boundary
    EP = np.ascontiguousarray(EP, dtype=np.float64)
    if EC is None:
        EC, lam = EP, 0.0
    EC = np.ascontiguousarray(EC, dtype=np.float64)
    if labels is None:
        labels = np.zeros((1, 1 << n), dtype=np.int16); K = 1
    labels = np.ascontiguousarray(np.atleast_2d(labels), dtype=np.int16)
    rs = np.array([] if rec_s is None else np.round(np.asarray(rec_s) * nsteps), dtype=np.int64)
    ss = np.array([] if snap_s is None else np.round(np.asarray(snap_s) * nsteps), dtype=np.int64)
    rec = np.zeros((len(rs), labels.shape[0], K))
    snaps = np.zeros((len(ss), 1 << n), dtype=np.complex128)
    psi = _anneal(n, EP, EC, float(lam), float(T), nsteps, bool(flipall), rs, labels, int(K), rec, ss, snaps)
    return psi, rec, snaps


# ----------------------------------------------------------------------------- sparse H(s) for spectra
def hamiltonian(n, EP, EC, s, flipall=False, lam=1.0):
    """scipy.sparse CSR matrix of H(s) in the same basis as the propagator."""
    import scipy.sparse as sp
    D = 1 << n
    x = np.arange(D, dtype=np.int64)
    rows = [x] * n; cols = [x ^ (1 << k) for k in range(n)]
    if flipall:
        rows.append(x); cols.append(x ^ (D - 1))
    r = np.concatenate(rows); c = np.concatenate(cols)
    K = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(D, D))
    d = s * np.asarray(EP) + (0.0 if EC is None else lam * s * (1 - s) * np.asarray(EC))
    return -(1 - s) * K + sp.diags(d)


# ----------------------------------------------------------------------------- field-free helpers (paper setting)
def fieldfree_setup(family, N, idx, m=None):
    """Paper setting in the even sector. Returns dict with n (= N-1 stored bits), EP, EC (catalyst C^(m)),
    Jm, C, E0, delta (Hamming distance to the ground-state manifold incl. global flip), eps = E/E_GS."""
    seed, Jm = make_instance(family, N, idx)
    m = FAMILIES[family]["m"] if m is None else m
    C = open_path(Jm, m)
    n = N - 1
    EP = diag_energy(n, *sector_fields(Jm))
    EC = diag_energy(n, *sector_fields(C))
    E0 = EP.min()
    gs = np.flatnonzero(EP <= E0 + 1e-9)
    delta = np.full(1 << n, N, dtype=np.int16)
    for g in gs:
        d = hamming_to(n, g)
        delta = np.minimum(delta, np.minimum(d, N - d))
    return dict(seed=seed, N=N, n=n, m=m, Jm=Jm, C=C, EP=EP, EC=EC, E0=E0, gs=gs, delta=delta, ratio=EP / E0)
