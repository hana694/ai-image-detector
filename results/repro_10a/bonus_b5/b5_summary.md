## Bonus B5 — hybrid CNN with an FFT channel (validation-only experiment)

Accuracy (%) on the 10,000 VALIDATION images (never the test set), mean ± std of 3 seeds. core = reproduced CNN (RGB); hybrid = same CNN with the log spectrum as 4th input channel.

| condition | Core CNN | Hybrid CNN | difference | Core AUC | Hybrid AUC |
|---|---|---|---|---|---|
| clean | 93.81 ± 0.31 | 92.53 ± 0.25 | -1.28 | 0.9839 | 0.9783 |
| jpeg_q100 | 93.78 ± 0.33 | 92.50 ± 0.29 | -1.28 | 0.9836 | 0.9781 |
| jpeg_q95 | 93.74 ± 0.34 | 92.57 ± 0.22 | -1.17 | 0.9835 | 0.9781 |
| jpeg_q90 | 93.67 ± 0.30 | 92.38 ± 0.24 | -1.29 | 0.9830 | 0.9773 |
| jpeg_q75 | 93.83 ± 0.29 | 92.51 ± 0.26 | -1.32 | 0.9838 | 0.9781 |
| jpeg_q50 | 88.12 ± 0.92 | 85.11 ± 2.79 | -3.01 | 0.9675 | 0.9655 |
| resize_x0.75 | 66.92 ± 1.10 | 59.80 ± 7.30 | -7.11 | 0.8808 | 0.8029 |
| resize_x0.5 | 63.51 ± 1.91 | 53.38 ± 3.35 | -10.13 | 0.7969 | 0.6207 |
| blur_s0.5 | 78.09 ± 1.64 | 73.00 ± 4.41 | -5.09 | 0.9553 | 0.9419 |
| blur_s1.0 | 63.09 ± 1.78 | 52.85 ± 2.62 | -10.24 | 0.7824 | 0.6121 |
| noise_s2 | 93.78 ± 0.31 | 92.42 ± 0.31 | -1.36 | 0.9837 | 0.9781 |
| noise_s5 | 93.61 ± 0.26 | 90.12 ± 1.27 | -3.49 | 0.9830 | 0.9761 |

Clean -> JPEG Q50 drop (points): Core 5.69 ± 0.73, Hybrid 7.42 ± 2.66
