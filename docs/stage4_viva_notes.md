# Stage 4 — frequency analysis: what the code does and how to defend it

## What exists
- `src/analysis/frequency.py` — one script, train split only, 5,000 REAL + 5,000 FAKE (seed 42).
- `results/fig_mean_spectrum.png`, `fig_spectrum_diff.png`, `fig_radial.png` and the same three for the noise residual (`fig_residual_*.png`).
- `results/frequency_stats.csv` — per ring: means, stds, difference, effect size.
- `results/frequency_findings.md` — the paragraph that names the band where REAL and FAKE differ most.
- `tests/test_analysis.py` — effect-size and band-summary helpers.

## 1. Why only training images
This is exploration: we look at the data to decide what features mean and what to expect. Looking at validation would be harmless for the test rule but would blur the line between exploring and evaluating; looking at test would break the single-test-run rule. The guide says train only.

## 2. The three figures
- **Mean spectrum**: average of the centred log spectra of 5,000 images per class. Averaging cancels image-specific content (each image has different objects) and keeps what is systematic for a class. Both panels share one colour scale so they can be compared directly. The DC pixel (mean brightness) is clipped: it is several times larger than every other coefficient and would turn the rest into one colour.
- **Difference map (FAKE − REAL)**: diverging colour map (red = more in FAKE, blue = more in REAL) with **symmetric limits around 0**, so white means "no difference" and equal-sized differences of opposite sign look equally strong (guide's "careful of": a non-symmetric scale hides or exaggerates small differences).
- **Radial profile**: the 16-ring profile per class, mean ± 1 standard deviation. The band shows how much images vary inside a class: two means can differ while the bands overlap heavily, which means a single image is hard to classify from that ring alone. Ring 0 (brightness) is left out of the plot, kept in the CSV.

## 3. Effect size instead of raw difference
Cohen's d = (mean FAKE − mean REAL) / pooled standard deviation. Raw differences at different rings are not comparable, because each ring has a different spread; d measures the difference in units of spread. Rule of thumb: |d| ≈ 0.2 small, 0.5 medium, ≥ 0.8 large. With 5,000 images per class almost any difference is statistically significant, so effect size, not a p-value, is the meaningful number.

## 4. Residual version
The same analysis on image − median3×3(image) isolates fine-scale noise. If the class difference also appears there, it lives in pixel-level detail (noise, texture, generator traces) rather than in large shapes.

## 5. Things to watch for in the figures
- Points at multiples of 4 cycles/image on the axes: the 8×8 JPEG block grid (32 / 8 = 4). Both classes are JPEG Q75 (Stage 1.5), so these should cancel in the difference map; if they don't, say so.
- A ring-shaped difference = isotropic (direction-independent) change in detail; a cross or isolated points = directional or periodic artefacts (e.g. from up-sampling).

## 6. Our actual findings (run on 2026-12-13)
- **Where:** the largest difference is in the highest rings, k = 14-15 (d = +0.87, +0.95). It grows steadily with frequency: ~0 at k = 2-4, small to medium at k = 5-13. REAL has slightly more energy at k = 1 (d = -0.15) and in brightness (DC, d = -0.28).
- **Residual:** FAKE has more noise energy at every ring (d = +0.35 to +0.85), strongest at k = 15 → the difference is fine detail / noise, not large shapes.
- **Direction (difference map):** NOT a ring. The excess energy in FAKE sits at high *vertical* frequencies close to the vertical axis = patterns that change quickly from row to row. Low vertical frequencies show no difference or slightly more in REAL. In the residual map the strongest point is at the highest vertical frequency with horizontal frequency ≈ 0.
- **JPEG grid:** no peaks at multiples of 4 cycles/image → the 8×8 block grid (shared, both Q75) cancels; it does not explain the class difference.
- **Size of the effect:** d < 1, so in the best ring the two classes still overlap by about 60%. No single frequency separates them; a classifier must combine features (Stage 5A).
- **Surprise vs our first guess:** from the sample grid we expected fakes to be *smoother*. The numbers show the opposite for fine detail. Lesson: visual impressions of 32×32 images are unreliable; measure.
- **Hypothesis (not tested):** the extra row-to-row detail may come from resizing high-resolution Stable Diffusion outputs to 32×32, while CIFAR-10 photos were downsampled with smoothing.
- **Consequence for our features:** the radial profile averages over all directions, so it dilutes this directional signal; separate horizontal and vertical profiles would be a reasonable ablation.

## Likely viva questions
1. *Does a difference in the mean spectrum mean a classifier will work?* — Not by itself: the ±1 std bands show the overlap between individual images; Stage 5A measures actual accuracy.
2. *Why 5,000 per class and not all 45,000?* — The mean is already very stable at 5,000 (standard error shrinks with √n); the guide fixes 5,000 to keep it fast.
3. *Why log spectrum and not power?* — Same reason as Stage 3: dynamic range; log makes the differences at mid/high frequencies visible and roughly comparable.
4. *How does this connect to the hypothesis?* — If the classes differ most at high frequencies, and JPEG quantisation removes high frequencies, the frequency-feature SVM should lose its advantage as quality drops.
5. *Why are your effect sizes only ~0.9 if the classes really differ?* — Because the difference is directional and the radial average mixes the strong vertical direction with weaker ones; and because image content varies a lot between images (large std).
6. *Could the difference be a JPEG artefact?* — Both classes have identical JPEG settings (Q75, 4:2:0, Stage 1.5), and the difference map has no block-grid peaks, so compression alone cannot explain it. It could still be a resizing/processing artefact of how CIFAKE was made rather than a trace of the generator itself — that is the dataset's main weakness (see Bonus B3/B4).
7. *What does this predict for JPEG robustness?* — The class difference lives at the highest frequencies, which JPEG quantisation removes first; so detectors relying on it should degrade at low quality, as pre-registered.
