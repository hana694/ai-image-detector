## Bonus B4 — validation-only experiment

Accuracy (%) on the 10,000 VALIDATION images (never the test set). CNN = mean ± std of 3 seeds.
core = frozen Core model; b4 = retrained with random JPEG quality 50-100.

| attack | CNN core | CNN b4 | SVM core | SVM b4 |
|---|---|---|---|---|
| clean | 93.81 ± 0.31 | 93.34 ± 0.40 | 89.67 | 89.24 |
| jpeg_q100 | 93.78 ± 0.33 | 93.25 ± 0.44 | 89.74 | 89.14 |
| jpeg_q95 | 93.74 ± 0.34 | 93.24 ± 0.40 | 89.62 | 89.18 |
| jpeg_q90 | 93.67 ± 0.30 | 93.18 ± 0.29 | 89.36 | 89.19 |
| jpeg_q75 | 93.83 ± 0.29 | 93.30 ± 0.41 | 89.76 | 89.24 |
| jpeg_q50 | 88.12 ± 0.92 | 92.05 ± 0.12 | 83.84 | 86.91 |
| resize_x0.75 | 66.92 ± 1.10 | 72.12 ± 2.36 | 52.85 | 53.97 |
| resize_x0.5 | 63.51 ± 1.91 | 67.37 ± 2.34 | 50.72 | 50.82 |
| blur_s0.5 | 78.09 ± 1.64 | 82.95 ± 1.86 | 62.73 | 64.52 |
| blur_s1.0 | 63.09 ± 1.78 | 66.22 ± 1.84 | 50.84 | 50.95 |
| noise_s2 | 93.78 ± 0.31 | 93.32 ± 0.31 | 89.58 | 89.02 |
| noise_s5 | 93.61 ± 0.26 | 92.96 ± 0.35 | 88.40 | 87.82 |

Clean -> JPEG Q50 accuracy drop (points):

- CNN: Core 5.69 -> B4 1.29 (std 0.73 / 0.36, 3 seeds)
- SVM: Core 5.83 -> B4 2.33
