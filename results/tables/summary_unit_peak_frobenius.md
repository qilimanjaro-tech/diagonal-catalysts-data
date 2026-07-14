# Unit-Peak Frobenius Norm Comparison

Norm convention: `sqrt(sum_{i<j} W_ij^2)` after normalizing each operator to peak `max|W_ij|=1`.
The full symmetric-matrix Frobenius norm is larger by `sqrt(2)` for every operator, so all ratios are unchanged.
Values below one mean the reinforced-problem control `C=H_P` has the larger ZZ-coupling norm.

| graph | order | selected | median ||Hp|| | median ||C|| | median ||C_new|| | median ||C||/||Hp|| | IQR ratio | C below Hp | median ||C_new||/||Hp|| | C_new below Hp |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3-regular n=20 | 2 |  | 3.288 | 3.002 | 2.890 | 0.914 | 0.845--0.984 | 81% | 0.880 | 88% |
| 3-regular n=20 | 3 |  | 3.288 | 3.264 | 3.232 | 1.014 | 0.905--1.102 | 46% | 1.007 | 48% |
| 3-regular n=20 | 4 | yes | 3.288 | 3.565 | 3.514 | 1.082 | 0.989--1.178 | 28% | 1.075 | 30% |
| 3-regular n=20 | 5 |  | 3.288 | 3.725 | 3.694 | 1.143 | 1.048--1.217 | 16% | 1.135 | 18% |
| 4-regular n=20 | 2 |  | 3.777 | 3.774 | 3.522 | 1.011 | 0.914--1.087 | 48% | 0.937 | 68% |
| 4-regular n=20 | 3 | yes | 3.777 | 3.824 | 3.717 | 1.009 | 0.875--1.160 | 48% | 0.976 | 55% |
| 4-regular n=20 | 4 |  | 3.777 | 4.083 | 3.963 | 1.072 | 0.955--1.178 | 32% | 1.052 | 40% |
| 4-regular n=20 | 5 |  | 3.777 | 4.195 | 4.094 | 1.113 | 1.001--1.201 | 25% | 1.088 | 29% |
| 5-regular n=20 | 2 | yes | 4.183 | 4.010 | 3.637 | 0.967 | 0.857--1.067 | 59% | 0.879 | 82% |
| 5-regular n=20 | 3 |  | 4.183 | 3.959 | 3.679 | 0.946 | 0.832--1.052 | 64% | 0.887 | 76% |
| 5-regular n=20 | 4 |  | 4.183 | 4.163 | 3.932 | 0.995 | 0.894--1.106 | 52% | 0.945 | 64% |
| 5-regular n=20 | 5 |  | 4.183 | 4.271 | 4.038 | 1.012 | 0.920--1.115 | 46% | 0.964 | 61% |
