"""Numbers of the connectivity table of Section 3.3, from existing results (no simulation).

n = 20, 200 instances per family (k3, k4, k5, sk), means:
    norm of H_P, S_C/S_J and frustration (sk_test_statics.csv), pulse at T = 10 (paper20_runs.csv, scheme s2_0.1): P(rho >= 0.95) and
    P(delta <= 2) without catalyst and with C^(2); ground state displaced by C^(2) at strength 1 and energy penalty of the displaced optima;
    equal-norm ramps at T = 10 (paper20_lam_runs.csv for k3, norm_test_runs.csv): advantage on the own optimum at m = 2 and m = 5, and
    advantage in P(rho >= 0.95) under H_P at m = 2 on the instances that keep / change their ground state.
n = 1024 (regular graphs): gamma sqrt(S_J/S_C) (static_by_order.csv, 50 instances per degree) and the local-descent displacement at strength 1
    (data/results_n1024/manifold_relax.csv, 100 / 50 / 50 instances).

    python3 scripts/plotting/conn_table.py        # prints the table and writes data/results_n20/conn_table.csv
"""
import os
import numpy as np, pandas as pd
O = "data/results_n20"; F = ["k3", "k4", "k5", "sk"]; rows = {}; iu = np.triu_indices(20, 1)
rows["norm of H_P"] = [float(np.sqrt((np.load(f"data/instances_n20/paper20_{f}.npz")["J"][:, iu[0], iu[1]] ** 2).sum(1)).mean()) for f in F]
S = pd.read_csv(os.path.join(O, "sk_test_statics.csv")); g = lambda q, c: [float(S.query(q)[S.query(q).fam == f][c].mean()) for f in F]
rows["S_C/S_J, m=2"] = g("m == 2", "SC_over_SJ"); rows["S_C/S_J, m=4"] = g("m == 4", "SC_over_SJ"); rows["frustration of H_P"] = g("m == 0", "frust")
R = pd.read_csv(os.path.join(O, "paper20_runs.csv")); R = R[(R.scheme == "s2_0.1") & (R["T"] == 10)].copy(); R["d2"] = R.ham0 + R.ham1 + R.ham2
for arm, lab in (("vanilla", "uncatalyzed"), ("m2", "C2")):
    for c, cl in (("p95", "P95"), ("d2", "P(d<=2)")): rows[f"pulse {cl}, {lab}"] = [float(R[(R.arm == arm) & (R.fam == f)][c].mean()) for f in F]
s2 = S[S.m == 2]; rows["displaced, m=2"] = [float(s2[s2.fam == f].displaced.mean()) for f in F]; rows["penalty of displaced optima, m=2"] = [float(s2[(s2.fam == f) & s2.displaced].penalty.mean()) for f in F]
L = pd.read_csv(os.path.join(O, "paper20_lam_runs.csv")); L = L[(L.fam == "k3") & L.lam.isin([0.0, 1.0])]; N = pd.concat([L, pd.read_csv(os.path.join(O, "norm_test_runs.csv"))]); N = N[N["T"] == 10]
b = N[N.m == 0].set_index(["fam", "idx"]); c = N[N.m > 0].merge(S[["fam", "idx", "m", "displaced"]], on=["fam", "idx", "m"])
for sc in ("pgs_end", "p95"): c["adv_" + sc] = c[sc].values - b[sc].reindex(pd.MultiIndex.from_frame(c[["fam", "idx"]])).values
q = lambda m, col, sel=None: [float((c[(c.m == m) & (c.fam == f)] if sel is None else c[(c.m == m) & (c.fam == f) & (c.displaced == sel)])[col].mean()) for f in F]
rows["equal norm, plain ramp own optimum"] = [float(b.loc[f].pgs_end.mean()) for f in F]
G = pd.concat([pd.read_csv(os.path.join(O, "paper20_ramp_runs.csv")), pd.read_csv(os.path.join(O, "sk_test_runs.csv"))]); G = G[(G.arm == "bare") & (G["T"] == 10)]
rows["as drawn, plain ramp own optimum"] = [float(G[G.fam == f].pgs_end.mean()) for f in F]
for m in (2, 3, 4, 5): rows[f"equal norm, own-optimum advantage, m={m}"] = q(m, "adv_pgs_end")
rows["equal norm, P95 advantage, m=2, kept"] = q(2, "adv_p95", False); rows["equal norm, P95 advantage, m=2, displaced"] = q(2, "adv_p95", True)
B = pd.read_csv(os.path.join(O, "static_by_order.csv")); B = B[B.N == 1024]; M = pd.read_csv("data/results_n1024/manifold_relax.csv"); M = M[np.isclose(M.lam, 1.0)]
for m in (2, 4):
    rows[f"n=1024 gamma sqrt(S_J/S_C), m={m}"] = [float(B[(B.k == k) & (B.m == m)]["align"].iloc[0]) for k in (3, 4, 5)] + [np.nan]
    rows[f"n=1024 descent displacement / n, m={m}"] = [float(M[(M.k == k) & (M.m == m)].dist.mean() / 1024) for k in (3, 4, 5)] + [np.nan]
T = pd.DataFrame(rows, index=F).T; T.to_csv(os.path.join(O, "conn_table.csv")); pd.set_option("display.width", 200); print(T.round(4).to_string())
