# Relative Improvement in Near-GS Hamming Mass

Observable: `P(delta <= 2)`, where delta is Hamming distance to the nearest ground state.
Order choice is fixed by family: 3-reg order 4, 4-reg order 3, 5-reg order 2.
Relative improvement is undefined when the selected baseline has zero sampled mass; `n_rel_defined` reports the number of finite ratios.

| graph | order | baseline | T | baseline median | catalyst median | median abs delta | median relative | IQR relative | improved | n rel |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3-regular n=20 | order 4 | vanilla | 2 | 0.0105 | 0.0397 | +0.0291 | +277% | +216% to +362% | 100% | 200/200 |
| 3-regular n=20 | order 4 | vanilla | 6 | 0.1008 | 0.3521 | +0.2520 | +239% | +126% to +334% | 94% | 200/200 |
| 3-regular n=20 | order 4 | vanilla | 10 | 0.1926 | 0.4952 | +0.2997 | +148% | +37% to +214% | 80% | 200/200 |
| 3-regular n=20 | order 4 | $C=H_p$ | 2 | 0.0206 | 0.0397 | +0.0193 | +98% | +61% to +140% | 98% | 200/200 |
| 3-regular n=20 | order 4 | $C=H_p$ | 6 | 0.1695 | 0.3521 | +0.1836 | +102% | +38% to +145% | 86% | 200/200 |
| 3-regular n=20 | order 4 | $C=H_p$ | 10 | 0.2855 | 0.4952 | +0.1990 | +64% | -4% to +109% | 73% | 200/200 |
| 4-regular n=20 | order 3 | vanilla | 2 | 0.0135 | 0.0426 | +0.0290 | +216% | +171% to +274% | 100% | 200/200 |
| 4-regular n=20 | order 3 | vanilla | 6 | 0.1315 | 0.3518 | +0.2216 | +165% | +106% to +210% | 94% | 200/200 |
| 4-regular n=20 | order 3 | vanilla | 10 | 0.2448 | 0.5327 | +0.2666 | +96% | +49% to +134% | 86% | 200/200 |
| 4-regular n=20 | order 3 | $C=H_p$ | 2 | 0.0243 | 0.0426 | +0.0184 | +76% | +48% to +104% | 99% | 200/200 |
| 4-regular n=20 | order 3 | $C=H_p$ | 6 | 0.2138 | 0.3518 | +0.1382 | +63% | +35% to +86% | 88% | 200/200 |
| 4-regular n=20 | order 3 | $C=H_p$ | 10 | 0.3453 | 0.5327 | +0.1738 | +43% | +10% to +66% | 79% | 200/200 |
| 5-regular n=20 | order 2 | vanilla | 2 | 0.0159 | 0.0408 | +0.0251 | +153% | +129% to +191% | 100% | 200/200 |
| 5-regular n=20 | order 2 | vanilla | 6 | 0.1585 | 0.3524 | +0.1967 | +115% | +80% to +139% | 99% | 200/200 |
| 5-regular n=20 | order 2 | vanilla | 10 | 0.2944 | 0.5445 | +0.2341 | +68% | +42% to +94% | 88% | 200/200 |
| 5-regular n=20 | order 2 | $C=H_p$ | 2 | 0.0272 | 0.0408 | +0.0137 | +50% | +33% to +65% | 100% | 200/200 |
| 5-regular n=20 | order 2 | $C=H_p$ | 6 | 0.2455 | 0.3524 | +0.1027 | +40% | +25% to +53% | 93% | 200/200 |
| 5-regular n=20 | order 2 | $C=H_p$ | 10 | 0.4041 | 0.5445 | +0.1306 | +28% | +12% to +39% | 80% | 200/200 |
