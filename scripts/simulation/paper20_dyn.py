"""Exact state-vector rerun of the paper's 20-spin dynamics (data/instances_n20, frozen from the public data repository).

Pulse  H(s) = -(1-s) sum X + s H_P + s(1-s) C,  s = t/T,  for the arms
    vanilla (C = 0), m2..m5 (the paper's open-path catalyst of that order), problem (C = H_P).
Integration schemes
    paper     the circuit the paper ran (qilisdk TrotterizedTimeEvolution, dt = 0.1): N = int(T // dt) slices
              (19, 59, 99 for T = 2, 6, 10), slice k at s = k/(N-1), each applied for dt, driver before the
              diagonal terms, first order.  The paper sampled it with 10,000 shots; here the state is exact.
    s2_<dt>   second-order (symmetric) splitting, round(T/dt) steps of length dt, s at the step midpoint.
Per (instance, T, arm, scheme): P(rho >= 0.90 / 0.95 / 0.98) with rho = E/E_0 (exact thresholds: p90, p95, p98; and
with the paper's rule on its 400-bin histogram, bin centre >= threshold: b90, b95, b98), ground-state probability,
<E>/E_0, mass in the 11 rho bands of Fig. 3 and in Hamming shells 0..10 around the optimum.

    python3 scripts/simulation/paper20_dyn.py --fams k3,k4,k5 --first 0 --last 200 --schemes paper,s2_0.05 --arms all --workers 4 --time-limit 150
Resumable: one part per (family, instance, scheme) in data/results_n20/parts; rerun the same command until it prints DONE.
"""
import os, sys, time, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np, pandas as pd
import lib, qalib, point1lib

DIR = "data/instances_n20"; OUT = "data/results_n20"; PARTS = os.path.join(OUT, "parts")
TIMES = (2.0, 6.0, 10.0); N = 20; n = 19
PAPER_ORDER = {"k3": 4, "k4": 3, "k5": 2}
BANDS = np.array([-np.inf, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001])
THR = (0.90, 0.95, 0.98)
_RANGES = None


def ranges():
    global _RANGES
    if _RANGES is None:
        _RANGES = pd.read_csv(os.path.join(DIR, "paper_energy_ranges.csv")).set_index(["k", "seed"])
    return _RANGES


def evolve_paper(EP, EC, lam, T, dt=0.1):
    """The paper's circuit: see module docstring."""
    nsl = int(T // dt); D = 1 << n; psi = np.full(D, 1.0 / np.sqrt(D), dtype=np.complex128)
    for k in range(nsl):
        s = k / (nsl - 1); th = (1.0 - s) * dt
        qalib._xrot(psi, n, np.cos(th), np.sin(th), True)
        qalib._phase(psi, EP, EC, dt * s, dt * lam * s * (1.0 - s))
    return psi


def evolve_s2(EP, EC, lam, T, dt):
    """Second-order splitting; the two half steps of the diagonal part that meet between kicks are applied as one."""
    nst = int(round(T / dt)); h = T / nst; D = 1 << n; psi = np.full(D, 1.0 / np.sqrt(D), dtype=np.complex128); a0 = b0 = 0.0
    for k in range(nst):
        s = (k + 0.5) / nst; th = (1.0 - s) * h; a = 0.5 * h * s; b = 0.5 * h * lam * s * (1.0 - s)
        qalib._phase(psi, EP, EC, a0 + a, b0 + b)
        qalib._xrot(psi, n, np.cos(th), np.sin(th), True)
        a0, b0 = a, b
    qalib._phase(psi, EP, EC, a0, b0)
    return psi


def setup(fam, i):
    z = np.load(os.path.join(DIR, f"paper20_{fam}.npz")); J = z["J"][i]; seed = int(z["seed"][i])
    EP = np.ascontiguousarray(qalib.diag_energy(n, *qalib.sector_fields(J))); E0 = EP.min(); rho = EP / E0
    x0 = int(np.argmin(EP)); d = qalib.hamming_to(n, x0).astype(np.int64); d = np.minimum(d, N - d)   # distance to the nearer optimum
    S = dict(J=J, seed=seed, EP=EP, E0=E0, rho=rho, ham=d, band=np.clip(np.digitize(rho, BANDS) - 1, 0, 10))
    S["top"] = [rho >= t - 1e-12 for t in THR]
    if fam in ("k3", "k4", "k5"):                                   # the paper's histogram rule
        r = ranges().loc[(int(fam[1]), seed)]; edges = np.linspace(r.e_lo, r.e_hi, 401)
        b = np.clip(np.searchsorted(edges, EP, side="right") - 1, 0, 399); cen = 0.5 * (edges[:-1] + edges[1:]) / r.E_min_exact
        S["btop"] = [cen[b] >= t for t in THR]
    return S


def observe(p, S):
    row = {f"p{int(round(100 * t))}": float(p[m].sum()) for t, m in zip(THR, S["top"])}
    if "btop" in S:
        row.update({f"b{int(round(100 * t))}": float(p[m].sum()) for t, m in zip(THR, S["btop"])})
    row["pgs"] = float(p[S["EP"] <= S["E0"] + 1e-9].sum()); row["rho_mean"] = float(p @ S["rho"])
    bm = np.bincount(S["band"], weights=p, minlength=11); hm = np.bincount(S["ham"], weights=p, minlength=11)
    row.update({f"band{k}": float(bm[k]) for k in range(11)}); row.update({f"ham{k}": float(hm[k]) for k in range(11)})
    return row


def catalyst(J, m):
    """The paper's C^(m) (same matrix as qalib.open_path, compiled path enumeration)."""
    return qalib.project_normalise(point1lib.paths_raw(J, m)[0], J)


def arms_of(fam, which):
    if which == "m5":
        return ["m5"]
    if which == "fixed":
        return ["vanilla", f"m{PAPER_ORDER[fam]}", "problem"]
    if which == "upto4":                                            # complete graphs: order 5 needs a faster path generator
        return ["vanilla", "m2", "m3", "m4", "problem"]
    return ["vanilla", "m2", "m3", "m4", "m5", "problem"]


def work(args):
    fam, i, scheme, which = args
    path = os.path.join(PARTS, f"{fam}_{i:03d}_{scheme}_{which}.csv")
    if os.path.exists(path):
        return 0
    S = setup(fam, i); EP = S["EP"]; rows = []
    for arm in arms_of(fam, which):
        if arm == "vanilla": EC, lam = EP, 0.0
        elif arm == "problem": EC, lam = EP, 1.0
        else: EC, lam = np.ascontiguousarray(qalib.diag_energy(n, *qalib.sector_fields(catalyst(S["J"], int(arm[1:]))))), 1.0
        for T in TIMES:
            psi = evolve_paper(EP, EC, lam, T) if scheme == "paper" else evolve_s2(EP, EC, lam, T, float(scheme.split("_")[1]))
            p = np.abs(psi) ** 2
            rows.append(dict(fam=fam, idx=i, seed=S["seed"], T=T, arm=arm, scheme=scheme, norm=float(p.sum()), **observe(p, S)))
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fams", default="k3,k4,k5"); ap.add_argument("--first", type=int, default=0); ap.add_argument("--last", type=int, default=200)
    ap.add_argument("--schemes", default="paper,s2_0.05"); ap.add_argument("--arms", default="all", choices=("all", "fixed", "upto4", "m5"))
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--time-limit", type=float, default=150.0)
    a = ap.parse_args(); os.makedirs(PARTS, exist_ok=True); t0 = time.time()
    psi = np.full(1 << n, 1.0 / np.sqrt(1 << n), dtype=np.complex128); qalib._xrot(psi, n, 1.0, 0.0, True); qalib._phase(psi, psi.real.copy(), psi.real.copy(), 0.0, 0.0)
    jobs = [(f, i, s, a.arms) for i in range(a.first, a.last) for f in a.fams.split(",") for s in a.schemes.split(",")]
    todo = [j for j in jobs if not os.path.exists(os.path.join(PARTS, f"{j[0]}_{j[1]:03d}_{j[2]}_{j[3]}.csv"))]
    done = 0
    with Pool(a.workers) as pool:
        it = pool.imap_unordered(work, todo)
        for _ in range(len(todo)):
            try:
                done += it.next(timeout=max(1.0, a.time_limit - (time.time() - t0)))
            except Exception:
                pool.terminate(); break
    left = len(todo) - done
    print(f"{done} parts written in {time.time() - t0:.0f} s; {left} left of {len(jobs)}" + ("  DONE" if left == 0 else ""))
