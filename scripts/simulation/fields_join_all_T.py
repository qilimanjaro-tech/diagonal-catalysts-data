"""Joins the per-run tables of the 20-spin local-field anneals over the three sweep times into one table per graph family.
Inputs:  data/results_fields_dyn20/fields_dyn20_runs.csv and fields_dyn20_m2_runs.csv        (T = 6, 14; fields_dyn20.py, fields_dyn20_m2.py)
         data/results_fields_dyn20_T2/fields_dyn20_runs.csv and fields_dyn20_m2_runs.csv     (T = 2; fields_dyn20_T2.py)
Outputs: <out dir>/k3_all_arms_all_T.csv and sk_all_arms_all_T.csv (read by fields_fig_response.py).
On 3-regular graphs the order-4 arms 'paper' and 'sparse' are renamed 'paper4' and 'sparse4'; the order-2 arms are 'paper2' and 'sparse2'.

    python3 scripts/simulation/fields_join_all_T.py [out dir, default data/results_fields_dyn20_T2]
"""
import os, sys
import pandas as pd
OUT = sys.argv[1] if len(sys.argv) > 1 else "data/results_fields_dyn20_T2"
X = pd.concat([pd.read_csv(os.path.join(d, f)) for d in ("data/results_fields_dyn20", "data/results_fields_dyn20_T2") for f in ("fields_dyn20_runs.csv", "fields_dyn20_m2_runs.csv")], ignore_index=True)
k3 = X.family == "k3"; X.loc[k3, "arm"] = X.loc[k3, "arm"].replace({"paper": "paper4", "sparse": "sparse4"})
os.makedirs(OUT, exist_ok=True)
for fam in ("k3", "sk"):
    Y = X[X.family == fam].sort_values(["T", "A", "arm", "idx"]).reset_index(drop=True); Y.to_csv(os.path.join(OUT, f"{fam}_all_arms_all_T.csv"), index=False, lineterminator="\n"); print(fam, len(Y), "rows")
