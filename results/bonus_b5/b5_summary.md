## Bonus B5 — hybrid CNN with an FFT channel (validation-only experiment)

Accuracy (%) on the 10,000 VALIDATION images (never the test set), mean ± std of 3 seeds. core = reproduced CNN (RGB); hybrid = same CNN with the log spectrum as 4th input channel.

| condition | Core CNN | Hybrid CNN | difference | Core AUC | Hybrid AUC |
|---|---|---|---|---|---|
| clean | 93.85 ± 0.19 | 92.73 ± 0.17 | -1.12 | 0.9843 | 0.9793 |
| jpeg_q100 | 93.75 ± 0.26 | 92.70 ± 0.20 | -1.04 | 0.9841 | 0.9790 |
| jpeg_q95 | 93.72 ± 0.28 | 92.67 ± 0.13 | -1.05 | 0.9841 | 0.9791 |
| jpeg_q90 | 93.68 ± 0.22 | 92.66 ± 0.02 | -1.02 | 0.9836 | 0.9782 |
| jpeg_q75 | 93.79 ± 0.19 | 92.71 ± 0.16 | -1.08 | 0.9842 | 0.9792 |
| jpeg_q50 | 88.58 ± 0.93 | 87.50 ± 0.50 | -1.09 | 0.9685 | 0.9664 |
| resize_x0.75 | 67.14 ± 1.83 | 58.46 ± 4.22 | -8.68 | 0.8859 | 0.8120 |
| resize_x0.5 | 63.09 ± 1.80 | 52.29 ± 1.22 | -10.80 | 0.8046 | 0.6204 |
| blur_s0.5 | 77.79 ± 2.14 | 70.25 ± 3.17 | -7.54 | 0.9562 | 0.9484 |
| blur_s1.0 | 62.96 ± 1.82 | 52.26 ± 1.22 | -10.70 | 0.7923 | 0.6160 |
| noise_s2 | 93.65 ± 0.26 | 92.77 ± 0.11 | -0.89 | 0.9841 | 0.9790 |
| noise_s5 | 93.31 ± 0.41 | 91.72 ± 1.01 | -1.58 | 0.9833 | 0.9770 |

Clean -> JPEG Q50 drop (points): Core 5.26 ± 0.97, Hybrid 5.23 ± 0.63
