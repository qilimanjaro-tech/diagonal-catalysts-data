"""Reference (best) states for the frozen n = 1024 instances that have none in data/results_sdp: same procedure and seeds as run.py /
run_sdp.py (best of 32 anneals of 60,000 sweeps, seed 1_000_003*idx + N). The states are saved in data/results_n1024/refs.

    python3 scripts/simulation/manifold_refs.py --fams k3 --first 51 --last 100 --workers 4 --time-limit 150      # repeat until DONE
    python3 scripts/simulation/manifold_refs.py --check k3_N1024_001                                              # reproduces the saved reference
"""
import os, sys, time, json, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np
import lib
import variants_static as V

OUT = os.path.join("data/results_n1024", "refs"); N = 1024; SWEEPS = 60000; RESTARTS = 32


def solve(name):
    rec = lib.load_instance(os.path.join("data/instances_n1024", name + ".npz")); J = rec["J"]; idx = int(name.split("_")[2])
    g, Eg, _ = lib.solve(lib.csr(J), N, SWEEPS, RESTARTS, 1_000_003 * idx + N)
    return g, float(Eg)


def one(name):
    dest = os.path.join(OUT, name + ".npz")
    if os.path.exists(dest) or os.path.exists(os.path.join("data/results_sdp", "parts", name + ".json")):
        return 0
    g, Eg = solve(name); np.savez_compressed(dest + ".tmp.npz", state=np.packbits(g > 0), E=Eg, N=N); os.replace(dest + ".tmp.npz", dest)
    return 1


def load_ref(name):
    """Reference state of an instance: data/results_sdp if present, else data/results_n1024/refs."""
    p = os.path.join("data/results_sdp", "parts", name + ".json")
    if os.path.exists(p):
        with open(p) as fh:
            return V.unpack(json.load(fh)["instance"]["state_ref"], N).astype(float)
    z = np.load(os.path.join(OUT, name + ".npz")); return 2.0 * np.unpackbits(z["state"])[:N] - 1.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fams", default="k3"); ap.add_argument("--first", type=int, default=51); ap.add_argument("--last", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--time-limit", type=float, default=150.0); ap.add_argument("--check", default="")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    J0 = np.zeros((8, 8)); J0[0, 1] = J0[1, 0] = 1.0; c0 = lib.csr(J0); lib.sa(c0[0], c0[1], c0[2], 8, 2, 1.0, 0.1, 1); lib.quench(c0, np.ones(8))
    if a.check:
        g, Eg = solve(a.check); r = load_ref(a.check); print(a.check, "energy", Eg, "identical to the saved reference:", bool((g == r).all() or (g == -r).all()), f"({time.time() - t0:.0f} s)"); sys.exit()
    jobs = [f"{f}_N{N}_{i:03d}" for i in range(a.first, a.last + 1) for f in a.fams.split(",")]
    todo = [j for j in jobs if not (os.path.exists(os.path.join(OUT, j + ".npz")) or os.path.exists(os.path.join("data/results_sdp", "parts", j + ".json")))]; done = 0
    with Pool(a.workers) as pool:
        it = pool.imap_unordered(one, todo)
        for _ in range(len(todo)):
            try:
                done += it.next(timeout=max(1.0, a.time_limit - (time.time() - t0)))
            except Exception:
                pool.terminate(); break
    left = len(todo) - done
    print(f"{done} references written in {time.time() - t0:.0f} s; {left} left of {len(jobs)}" + ("  DONE" if left == 0 else ""))
