## Bonus B4 — validation-only experiment

Accuracy (%) on the 10,000 VALIDATION images (never the test set). CNN = mean ± std of 3 seeds.
core = frozen Core model; b4 = retrained with random JPEG quality 50-100.

| attack | CNN core | CNN b4 | SVM core | SVM b4 |
|---|---|---|---|---|
| clean | 93.85 ± 0.19 | 93.21 ± 0.13 | 89.67 | 89.24 |
| jpeg_q100 | 93.75 ± 0.26 | 93.14 ± 0.14 | 89.73 | 89.14 |
| jpeg_q95 | 93.72 ± 0.28 | 93.10 ± 0.14 | 89.62 | 89.18 |
| jpeg_q90 | 93.68 ± 0.22 | 93.05 ± 0.10 | 89.36 | 89.19 |
| jpeg_q75 | 93.79 ± 0.19 | 93.18 ± 0.14 | 89.76 | 89.24 |
| jpeg_q50 | 88.58 ± 0.93 | 92.10 ± 0.19 | 83.84 | 86.91 |
| resize_x0.75 | 67.14 ± 1.83 | 72.67 ± 2.55 | 52.85 | 53.97 |
| resize_x0.5 | 63.09 ± 1.80 | 67.80 ± 2.74 | 50.72 | 50.82 |
| blur_s0.5 | 77.79 ± 2.14 | 83.06 ± 0.98 | 62.73 | 64.52 |
| blur_s1.0 | 62.96 ± 1.82 | 66.73 ± 2.45 | 50.83 | 50.95 |
| noise_s2 | 93.65 ± 0.26 | 93.13 ± 0.10 | 89.57 | 89.02 |
| noise_s5 | 93.31 ± 0.41 | 92.72 ± 0.26 | 88.40 | 87.82 |

Clean -> JPEG Q50 accuracy drop (points):

- CNN: Core 5.26 -> B4 1.11 (std 0.97 / 0.07, 3 seeds)
- SVM: Core 5.83 -> B4 2.33
