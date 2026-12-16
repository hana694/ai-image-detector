# Bonus B4 — validation-only experiment: findings

All numbers are on the 10,000 VALIDATION images (run 2026-12-16, T4, commit 5751a56). The CIFAKE test set was never used, and these numbers are not comparable with the Stage 8A test tables. Sanity check: all 48 Core rows were identical to the stored Stage 6 / 6.6 rows.

## 1. Main result: JPEG augmentation removes most of the Q50 drop

| | Core | B4 (JPEG-augmented) |
|---|---|---|
| CNN clean accuracy (3 seeds) | 93.85 ± 0.19 | 93.21 ± 0.13 |
| CNN JPEG Q50 accuracy | 88.58 ± 0.93 | **92.10 ± 0.19** |
| CNN clean→Q50 drop (points) | 5.26 ± 0.97 | **1.11 ± 0.07** |
| SVM clean accuracy | 89.67 | 89.24 |
| SVM JPEG Q50 accuracy | 83.84 | **86.91** |
| SVM clean→Q50 drop (points) | 5.83 | **2.33** |

- **Verdict (rule fixed before the run, viva notes section 7):** B4 improves JPEG robustness for **both** models.
  - CNN: the drop shrinks by 4.15 points, about 4 times the Core seed std (0.97).
  - Each seed improves at Q50 against its own Core seed (same initial weights and shuffle order): +2.81, +4.47 and +3.28 points.
- **Cost:** clean accuracy falls slightly, by 0.64 points for the CNN (every seed, −0.52 to −0.80) and 0.43 for the SVM. Q95–Q75 follow clean for every model, as expected, because the images are already Q75.
- The B4 CNN's Q50 spread is also much smaller (std 0.19 vs 0.93). Its behaviour under compression no longer depends on the seed.

## 2. Why it works: the false alarms disappear
At Q50 the Core models mostly called REAL images FAKE (8B finding): the CNN averaged 986 false positives vs 156 misses; the SVM 1,262 vs 354. Strong compression adds block and ringing artefacts, and the Core models read these as "generated".

After B4, CNN false positives at Q50 fall to 413 (misses rise to 377, a balanced error); SVM false positives fall to 811 (misses 498). The models learned that JPEG artefacts are not evidence of a fake image. The price is a few more FAKE→REAL errors.

## 3. Side effect: the CNN is also more robust to low-pass attacks (partially)

| CNN accuracy | Core | B4 | change per seed (0/1/2) |
|---|---|---|---|
| resize ×0.75 | 67.14 | 72.67 | +2.4 / +5.2 / +9.0 |
| resize ×0.5 | 63.09 | 67.80 | +1.4 / +4.8 / +8.0 |
| blur σ 0.5 | 77.79 | 83.06 | +4.4 / +3.8 / +7.6 |
| blur σ 1.0 | 62.96 | 66.73 | +0.6 / +3.6 / +7.1 |
| noise σ 5 | 93.31 | 92.72 | −0.4 / −0.8 / −0.5 (= the clean cost) |

- Every seed improves under every resize and blur level, but the size varies a lot between seeds (+0.6 to +9.0).
- The errors stay one-sided (FAKE→REAL), with fewer misses: FAKE recall at resize ×0.75 rises from 0.35 to 0.48.
- Interpretation: JPEG at Q50–75 also removes fine high-frequency detail, so the B4 CNN learned to rely a little less on that detail. That is why it helps against blur and resize too.
- It is far from a fix: the B4 CNN is still 20–26 points below clean under these attacks.
- The B4 SVM barely changes under blur and resize (+0.0 to +1.8). Its 23 features are fixed measurements of high-frequency energy, so retraining can only move its decision boundary, not change what it measures.

## 4. Limits
- Validation only: the validation set was used before (tuning, robustness development), so treat these as comparisons between models scored on the same images, not as estimates of accuracy on new data.
- Same JPEG encoder (Pillow, 4:2:0) for training and evaluation, which is the easiest case. Other encoders or double compression were not tested.
- One SVM model, so there is no seed spread for it.
- This does not change the pre-registered hypothesis test: that was decided once, on test, in Stage 8A, with the Core models. (With B4 models the SVM still drops more than the CNN: 2.33 vs 1.11 points.)
