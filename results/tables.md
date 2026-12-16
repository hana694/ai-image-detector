# Stage 8A tables — Test

Built by `src/eval/test_report.py` from `test_results.csv`, `test_robustness.csv` and `test_predictions.csv.gz`; nothing is typed by hand. Run: commit `bb0c2e861111`, 2026-12-16T16:32:56+00:00, Tesla T4, n = 20,000 (10,000 REAL / 10,000 FAKE). Accuracy in %, positive class = FAKE.

## Table 1 — Clean images

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Validation acc. | Test − val. |
|---|---|---|---|---|---|---|---|
| Baseline (pixels) | 67.42 | 68.14 | 65.43 | 66.76 | 73.42 | 67.25 | +0.17 |
| SVM (DIP features) | 89.42 | 88.66 | 90.41 | 89.53 | 95.82 | 89.67 | -0.25 |
| CNN seed0 | 93.47 | 94.92 | 91.87 | 93.37 | 98.35 | 93.94 | -0.47 |
| CNN seed1 | 93.53 | 93.35 | 93.73 | 93.54 | 98.32 | 93.97 | -0.44 |
| CNN seed2 | 93.41 | 94.76 | 91.90 | 93.31 | 98.20 | 93.63 | -0.22 |
| **CNN mean ± std (3 seeds)** | 93.47 ± 0.06 | 94.34 ± 0.86 | 92.50 ± 1.07 | 93.41 ± 0.12 | 98.29 ± 0.08 | 93.85 | -0.38 |
| CNN reference seed | 93.47 | 94.92 | 91.87 | 93.37 | 98.35 | 93.94 | -0.47 |

**D9 reproduction check:** CNN test accuracy 93.47 ± 0.06% (mean ± std of 3 seeds) vs the paper's 92.98% -> difference +0.49 points -> **reproduced** (tolerance ± 3 points).

## Table 2 — Accuracy under each degradation

| Attack | PSNR luma (dB) | Baseline | SVM | CNN mean ± std | CNN reference | Most accurate |
|---|---|---|---|---|---|---|
| clean | — | 67.42 | 89.42 | 93.47 ± 0.06 | 93.47 | CNN |
| jpeg_q100 | 56.64 | 67.20 | 89.41 | 93.36 ± 0.12 | 93.35 | CNN |
| jpeg_q95 | 51.14 | 67.40 | 89.45 | 93.34 ± 0.12 | 93.34 | CNN |
| jpeg_q90 | 43.96 | 67.51 | 89.11 | 93.39 ± 0.12 | 93.47 | CNN |
| jpeg_q75 | 55.45 | 67.50 | 89.44 | 93.41 ± 0.12 | 93.43 | CNN |
| jpeg_q50 | 29.52 | 65.43 | 83.76 | 88.41 ± 1.04 | 89.44 | CNN |
| resize_x0.75 | 26.66 | 63.54 | 52.81 | 67.10 ± 1.92 | 67.08 | CNN |
| resize_x0.5 | 23.61 | 62.51 | 50.66 | 63.13 ± 1.80 | 63.30 | CNN |
| blur_s0.5 | 33.24 | 66.56 | 62.30 | 77.34 ± 1.81 | 77.09 | CNN |
| blur_s1.0 | 24.02 | 62.73 | 50.68 | 62.84 ± 1.74 | 63.24 | CNN |
| noise_s2 | 45.55 | 64.82 | 89.43 | 93.38 ± 0.12 | 93.35 | CNN |
| noise_s5 | 37.69 | 59.60 | 88.53 | 92.95 ± 0.40 | 93.00 | CNN |

## Table 3 — Accuracy drop vs clean (points; positive = worse)

| Attack | Baseline | SVM | CNN mean ± std | CNN seed0 | CNN seed1 | CNN seed2 |
|---|---|---|---|---|---|---|
| jpeg_q100 | 0.22 | 0.01 | 0.11 ± 0.07 | 0.13 | 0.03 | 0.16 |
| jpeg_q95 | 0.02 | -0.02 | 0.13 ± 0.06 | 0.14 | 0.07 | 0.19 |
| jpeg_q90 | -0.09 | 0.31 | 0.09 ± 0.08 | 0.00 | 0.09 | 0.16 |
| jpeg_q75 | -0.08 | -0.01 | 0.06 ± 0.06 | 0.05 | 0.01 | 0.13 |
| jpeg_q50 | 1.99 | 5.67 | 5.06 ± 1.06 | 4.03 | 6.16 | 4.98 |
| resize_x0.75 | 3.88 | 36.61 | 26.37 ± 1.86 | 26.40 | 24.50 | 28.22 |
| resize_x0.5 | 4.91 | 38.76 | 30.34 ± 1.74 | 30.17 | 28.69 | 32.16 |
| blur_s0.5 | 0.86 | 27.13 | 16.13 ± 1.76 | 16.39 | 14.27 | 17.75 |
| blur_s1.0 | 4.69 | 38.74 | 30.63 ± 1.68 | 30.24 | 29.19 | 32.48 |
| noise_s2 | 2.60 | -0.01 | 0.09 ± 0.06 | 0.13 | 0.02 | 0.13 |
| noise_s5 | 7.82 | 0.89 | 0.51 ± 0.34 | 0.47 | 0.20 | 0.88 |

## Table 4 — Pre-registered hypothesis (HYPOTHESIS.md)

Rule: the prediction "the SVM loses accuracy faster than the CNN under JPEG" is **falsified** if the SVM's clean -> Q50 accuracy drop is smaller than or equal to the CNN's drop (CNN = mean over its 3 seeds).

| Quantity | Value (points) |
|---|---|
| SVM drop, clean -> Q50 | 5.66 |
| CNN seed0 drop | 4.03 |
| CNN seed1 drop | 6.16 |
| CNN seed2 drop | 4.98 |
| CNN mean ± std drop | 5.06 ± 1.07 |
| Margin = SVM drop − CNN mean drop | +0.60 |

**Verdict (test, pre-registered rule): prediction SUPPORTED.**

Supplementary (not part of the rule): paired bootstrap over the 20,000 images (2000 resamples, seed 42) gives a 95% interval for the margin of [+0.06, +1.13] points; 1.2% of resamples have margin <= 0. The interval covers image sampling only; the seed-to-seed spread of the CNN drop is the ± above. Number of seeds whose drop exceeds the SVM's: 1 of 3.

Validation preview (Stage 6.6) for comparison: SVM drop 5.83 vs CNN mean 5.26 ± 0.97 points -> supported (weak evidence, as recorded).

## Table 5 — Research question: is the SVM more accurate than the CNN at each JPEG quality?

| Quality | SVM | CNN mean | SVM − CNN (points) |
|---|---|---|---|
| clean (Q75 files) | 89.42 | 93.47 | -4.05 |
| Q100 | 89.41 | 93.36 | -3.95 |
| Q95 | 89.45 | 93.34 | -3.89 |
| Q90 | 89.11 | 93.39 | -4.28 |
| Q75 | 89.44 | 93.41 | -3.97 |
| Q50 | 83.76 | 88.41 | -4.65 |

Figures: `fig_jpeg_curve_test.png`, `fig_robustness_resize_test.png`, `fig_robustness_blur_test.png`, `fig_robustness_noise_test.png` (CNN band = ± 1 std over seeds).
