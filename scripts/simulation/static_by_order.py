"""Statics of H_P + C^(m), m = 2..5, at strength 1 (unit-peak catalyst) on the large frozen instances (n = 64, 256, 1024,
3-, 4-, 5-regular), from the block statistics stored by variants_static.py (data/results_variants/parts). Exact shell means and
widths (Theorem 1) about the reference state of each instance (best state found by simulated annealing).

Per instance and order: gamma (C(z*) = gamma H_P(z*)), align = gamma sqrt(S_J/S_C), S_C/S_J, couplers per spin, and the mean
adjacent-shell overlap ov_d = max[0, 1 - r_d] over the bands inner (d < 0.2 n), outer (0.35 n < d < n/2) and all d < n/2,
for H_P and for H_P + C; gain_inner, gain_outer = mean of r_d(H_P + C)/r_d(H_P) over the same bands (d >= 1), gain_far =
(1 + gamma)/sqrt(1 + S_C/S_J), its value for d near n/2; cross = smallest d/n from which the separation improves at every shell.

    python3 scripts/simulation/static_by_order.py        # data/results_n20/static_by_order_instances.csv, static_by_order.csv
"""
import glob, json, os
import numpy as np, pandas as pd
SRC = "data/results_variants"; OUT = "data/results_n20"
pd.set_option("display.width", 250)


def shells(n):
    d = np.arange(n // 2 + 1, dtype=float); D = n * (n - 1.0) * (n - 2) * (n - 3); t = (n - 2 * d) ** 2
    m2 = (t - n) / (n * (n - 1.0)); m4 = (t * t - (6 * n - 8) * t + 3 * n * n - 6 * n) / D
    return 16 * d * (d - 1) * (n - d) * (n - d - 1) / D, 4 * d * (n - d) * (t - n + 2) / D, m4 - m2 * m2, m2


def overlap(q, lam, sh):
    a, b, c, m2 = sh; n = q["n"]; g = 1 + lam * q["gamma"]
    R = n * (g * g * q["fbar"] ** 2 + q["Vff"] + 2 * lam * q["Vfc"] + lam * lam * q["Vcc"])
    sd = np.sqrt(np.maximum(a * (q["SJ"] + lam * lam * q["SC"]) + b * R + c * (g * q["EP"]) ** 2, 0.0))
    r = (m2[1:] - m2[:-1]) * q["EP"] * g / (sd[:-1] + sd[1:])
    return np.maximum(0.0, 1.0 - r), r


def scalars(S, i, base):
    """Order index i of the stored paper blocks, rescaled to unit peak."""
    E = np.array(S["E"]); G = np.array(S["G"]); bJ = np.array(S["bJ"]); mean = np.array(S["mean"]); M2 = np.array(S["M2"]); cov = M2 - np.outer(mean, mean)
    u = 1.0 / S["peak"][i]; t = u * bJ[i] / base["SJ"]
    return dict(n=base["N"], EP=base["EP"], SJ=base["SJ"], fbar=base["fbar"], Vff=base["Vff"], t=t, gamma=(u * E[i] - t * base["EP"]) / base["EP"],
                SC=u * u * G[i, i] - t * t * base["SJ"], Vfc=u * cov[0, 1 + i] - t * base["Vff"], Vcc=u * u * cov[1 + i, 1 + i] - 2 * t * u * cov[0, 1 + i] + t * t * base["Vff"])


rows = []
for f in sorted(glob.glob(os.path.join(SRC, "parts", "*.json"))):
    p = json.load(open(f)); n = p["N"]; sh = shells(n); d = np.arange(n // 2); inner = d < 0.2 * n; outer = d > 0.35 * n
    for i, m in enumerate((2, 3, 4, 5)):
        q = scalars(p["paper"], i, p); o0, r0 = overlap(q, 0.0, sh); o1, r1 = overlap(q, 1.0, sh); g = r1[1:] / r0[1:]
        worse = np.flatnonzero(g < 1.0); cross = (worse.max() + 2) / n if len(worse) else 1.0 / n       # separation improves for every d >= cross * n
        rows.append(dict(k=p["k"], N=n, idx=p["idx"], m=m, gamma=q["gamma"], align=q["gamma"] * np.sqrt(q["SJ"] / q["SC"]), SC_over_SJ=q["SC"] / q["SJ"], t=q["t"],
                         couplers_per_spin=p["paper"]["nnz"][i] / n, HP_inner=o0[inner].mean(), inner=o1[inner].mean(), HP_outer=o0[outer].mean(), outer=o1[outer].mean(),
                         HP_all=o0.mean(), all=o1.mean(), gain_inner=g[inner[1:]].mean(), gain_outer=g[outer[1:]].mean(), gain_far=(1 + q["gamma"]) / np.sqrt(1 + q["SC"] / q["SJ"]), cross=cross,
                         shells_lower=float((o1 < o0 - 1e-12).mean())))
D = pd.DataFrame(rows); os.makedirs(OUT, exist_ok=True); D.to_csv(os.path.join(OUT, "static_by_order_instances.csv"), index=False)
M = D.groupby(["N", "k", "m"]).agg(n=("idx", "size"), gamma=("gamma", "mean"), gamma_pos=("gamma", lambda v: (v > 0).mean()), align=("align", "mean"), SC_over_SJ=("SC_over_SJ", "mean"),
                                    couplers_per_spin=("couplers_per_spin", "mean"), HP_inner=("HP_inner", "mean"), inner=("inner", "mean"), HP_outer=("HP_outer", "mean"), outer=("outer", "mean"),
                                    HP_all=("HP_all", "mean"), all=("all", "mean"), gain_inner=("gain_inner", "mean"), gain_outer=("gain_outer", "mean"), gain_far=("gain_far", "mean"),
                                    cross=("cross", "mean"), cross_max=("cross", "max"), shells_lower=("shells_lower", "mean"),
                                    max_abs_t=("t", lambda v: np.abs(v).max())).reset_index()
M.to_csv(os.path.join(OUT, "static_by_order.csv"), index=False); print(M.round(3).to_string(index=False))
