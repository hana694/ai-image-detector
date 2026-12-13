# Stage 6 — robustness engine: what the code does and how to defend it

## What exists
- `src/attacks.py` — 6.1 the degradations: JPEG (quality 100/95/90/75/50), resize (×0.75, ×0.5, then back to 32×32), Gaussian blur (σ = 0.5, 1 px), Gaussian noise (σ = 2, 5 grey levels), plus `identity` and `psnr`.
- `src/eval/robustness.py` — 6.2 runner, 6.3 sanity checks on the real run, 6.4/6.5 figures.
- `results/val_robustness.csv` — one row per (model, attack): all shared metrics + accuracy drop vs clean + PSNR (RGB and luma).
- `results/fig_jpeg_curve.png`, `fig_robustness_resize.png`, `fig_robustness_blur.png`, `fig_robustness_noise.png`.
- `tests/test_robustness.py` — 9 tests. `notebooks/06_robustness.ipynb` + the Stage 6 section of `full_project.ipynb`.

## 1. The research question this stage answers
Do detectors that rely on frequency traces lose their advantage when images are compressed, as they are on every website and messaging app? HYPOTHESIS.md predicts that the SVM's accuracy drops more from clean to JPEG Q50 than the CNN's. Stage 6 builds the measuring instrument; the CNN joins in 6.6 (Habiba); test-set curves come only from Stage 8A.

## 2. Why JPEG can destroy frequency traces (the guide's question)
JPEG works on 8×8 blocks. Each block is transformed with the DCT (a frequency transform, like a local FFT); each of the 64 coefficients is divided by a number from the quantisation table and rounded. The table has **large divisors for high frequencies** (the eye barely sees them), so fine detail is rounded to zero first, and lower quality = larger divisors.
Stage 4 showed that REAL and FAKE differ most at the **highest frequencies** (rings 14–15, residual noise). These are exactly the coefficients JPEG removes first. So a detector built on high-frequency energy, noise residuals and fine texture is expected to lose its signal as quality drops — the features of FAKE images become as "smooth" as those of REAL ones.
On 32×32 images the effect is strong: the whole image is only 16 blocks, and there is no large smooth area where the damage could hide (guide: "a finding, not a bug").

## 3. The clean images are already JPEG Q75 (Stage 1.5)
Every "attack" here is a **second** compression. Consequences to say in the viva:
- **Q95/Q90** should change little: the detail they would remove was already removed at Q75.
- **Q75 again** can change *less* than Q90 — re-quantising with the same table is almost idempotent (the coefficients are already multiples of the divisors). If the curve is not monotonic at Q75, this is the reason, not a bug. Check the `psnr_luma_db` column.
- **Q50** is the first level harsher than the original compression: the real test.
- **Q100** is added only for the sanity check (≈ no change).

## 4. The Detector interface and why it prevents the main bug
Every model is an object with `name` and `predict_proba(images)`: raw uint8 images (N, 32, 32, 3) in, P(fake) (N,) out. The runner only ever passes **degraded pixels**; each detector recomputes its own input inside (`SVMDetector` → the 23 features; `BaselineDetector` → the 3,072 pixels). The cached clean features from Stage 3 are never visible to the runner, so a "stale feature" bug (scoring degraded images with clean features, which would make every model look perfectly robust) is impossible by construction. `test_runner_feeds_degraded_pixels_not_clean_ones` proves the detector receives the attacked images. Adding the CNN (6.6) = one wrapper class + one line in `main()`; the runner does not change.

## 5. The sanity checks (6.3)
- **Identity = exact clean accuracy**: the `clean` attack is a copy, so its accuracy must equal Stage 5A's validation accuracy to the last digit. The runner asserts this against `val_results.csv` (a mismatch = a bug in one path). A unit test checks the same on toy data.
- **JPEG Q100 ≈ clean**: within 1 point. Reported, not enforced: if it fails, a detector is fragile even to a near-lossless re-encode, which must be investigated before trusting the curves.
- The interface is checked on every call: P(fake) must be finite, shape (N,), inside [0, 1].

## 6. The attacks and their parameters
- **JPEG**: Pillow, in memory (no files), 4:2:0 chroma subsampling like the CIFAKE files.
- **Resize**: down with area averaging (what most software does when shrinking), up with bilinear interpolation. ×0.5 → 16×16: everything above 8 cycles/image is gone for good.
- **Blur**: Gaussian low-pass, σ in pixels; σ = 1 already removes most of rings 10–16.
- **Noise**: additive Gaussian in grey levels with a fixed seed (identical every run). Noise *adds* high-frequency energy — it can push REAL images towards looking "fake" to a detector that relies on noise energy.
- **PSNR** (peak signal-to-noise ratio) puts all attacks on one scale: 10·log10(255² / MSE) in dB; higher = smaller change, ∞ = identical. Two versions: RGB, and **luma** (brightness only, what our grayscale features see). JPEG's 4:2:0 subsampling changes colour even at Q100, so RGB PSNR understates how little the brightness changes.

## 7. Why all 10,000 validation images
Each attack is scored on the full validation set: accuracy has a standard error of about 0.3 points, so a drop of 1–2 points is real. Cost: 12 image sets × feature extraction ≈ 10 min on CPU.

## 8. Reading the figures
x-axis = attack strength (mildest left), "clean" first; y-axis = validation accuracy; dashed line = chance (50%). Colour and marker follow the model in every figure (SVM blue circles, baseline orange squares, CNN green triangles later). The number at the end of each line is the accuracy at the strongest level. What matters is the **drop** from clean, which is also in the CSV (`acc_drop_vs_clean`).

## 9. Our actual results (run on 2026-12-13, 10,000 validation images)
| Attack | PSNR RGB / luma (dB) | Baseline acc (%) | SVM acc (%) | SVM drop (points) |
|---|---|---|---|---|
| clean | ∞ | 67.25 | 89.67 | 0 |
| JPEG Q100 | 44.1 / 56.7 | 67.01 | 89.73 | −0.06 |
| JPEG Q95 | 43.3 / 51.2 | 67.58 | 89.62 | 0.05 |
| JPEG Q90 | 40.8 / 44.0 | 67.36 | 89.36 | 0.31 |
| JPEG Q75 | 47.1 / 55.5 | 67.31 | 89.76 | −0.09 |
| JPEG Q50 | 28.1 / 29.5 | 65.58 | **83.84** | **5.83** |
| resize ×0.75 | 26.6 | 63.19 | **52.85** | 36.82 |
| resize ×0.5 | 23.6 | 62.96 | **50.72** | 38.95 |
| blur σ 0.5 | 33.2 | 66.62 | **62.73** | 26.94 |
| blur σ 1.0 | 24.0 | 62.72 | **50.83** | 38.84 |
| noise σ 2 | 42.1 / 45.6 | 63.69 | 89.57 | 0.10 |
| noise σ 5 | 34.2 / 37.7 | 58.71 | 88.40 | 1.27 |

- **Sanity checks passed:** clean = Stage 5A exactly for both models (89.67 / 67.25); Q100 within 0.06 (SVM) and 0.24 (baseline) points of clean.
- **JPEG down to Q75 changes nothing** (all within ±0.3 points, i.e. within one standard error). Because the images were already Q75, these re-encodes remove almost nothing new. **Q75 again** has a *higher* PSNR (47.1 dB) than Q90 (40.8 dB): re-quantising with the same table is almost idempotent — Section 3's prediction confirmed.
- **JPEG Q50 is the first real hit:** SVM 89.67 → 83.84 (−5.8 points), baseline −1.7. The SVM still works, but it loses about 3× more than the pixel baseline. This SVM drop (5.83 points) is the number the pre-registered hypothesis compares against the CNN's drop (Stage 6.6, Habiba).
- **Low-pass attacks destroy the SVM:** resize and blur σ = 1 push it to chance (50.7–52.9%); even the mild blur σ = 0.5 (33 dB, a *smaller* pixel change than JPEG Q50's 29.5 dB luma) costs 27 points. So it is not just "how much the image changed" but *which frequencies*: blur/resize remove exactly the highest rings that Stage 4 found most different (k = 14–15), while JPEG Q50 still keeps part of them. Strong, direct evidence that the SVM's signal is fine high-frequency detail.
- **Noise barely affects the SVM** (−1.3 at σ = 5) but hurts the baseline (−8.5). Interpretation (hypothesis): σ = 5 noise is small compared with the natural residual noise of the images (residual std ≈ 12–15 grey levels), so the SVM's noise features shift only a little; the linear pixel model is sensitive because noise changes every pixel value it multiplies by a weight.
- **Two failure modes in opposite directions (precision/recall, positive = FAKE):**
  - *Low-pass attacks → everything looks REAL.* Recall for FAKE falls to 0.06 (resize ×0.75), 0.03 (resize ×0.5, blur σ 1), 0.26 (blur σ 0.5), while precision stays high. Once the fine detail is gone, fakes lose the "extra high-frequency energy" that marks them, so the SVM calls almost everything REAL; accuracy ≈ 50% because the classes are balanced.
  - *JPEG Q50 → more REAL images look FAKE.* Recall rises (0.907 → 0.929) and precision falls (0.888 → 0.786): the accuracy loss comes from false alarms on real images. Likely reason (hypothesis): strong quantisation creates 8×8 block edges and ringing, i.e. new high-frequency structure, which the SVM reads as a "fake" trace.
  - Viva line: "the detector does not just get noisier: blur hides fakes, heavy JPEG frames real images."
- **The baseline is the most robust and the weakest:** it never collapses (63–68%) because it does not depend on fine detail — but it was never good.
- **Answer so far (validation, 2 of 3 models):** the frequency-feature detector is accurate on clean images and robust to mild JPEG, but fragile to anything that removes high frequencies. Whether the CNN is more robust is decided after 6.6, and the final numbers come from the test set in 8A.

## Likely viva questions
1. *How do you know the degraded images were really re-featurised?* — Section 4: the runner never sees features; a test proves the detector receives attacked pixels; and the curves move.
2. *Why is Q90 not worse than clean?* — Section 3: the images were already Q75.
3. *Why did accuracy fall to ~50% and not below?* — A detector that has lost its signal tends to predict one class for everything; with balanced classes that gives 50%. Look at precision/recall in the CSV to see which class it collapses to.
4. *Why not attack the test set too?* — Test curves are produced exactly once, in Stage 8A, with frozen models; doing it now would let the results influence later decisions.
5. *Is noise a fair attack for a noise-based feature?* — Yes, that is the point: real-world images get sensor and transmission noise; a detector that reads "more noise = fake" is fooled by it.
6. *Could the SVM be made robust?* — Possible extension: train on a mix of clean and compressed images (augmentation). Out of scope for the core; it would be a new experiment.
