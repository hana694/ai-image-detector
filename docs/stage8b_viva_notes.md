# Stage 8B — Failure analysis: what the code does and how to defend it

## What exists
- `src/analysis/failures.py` — reads ONLY the saved Stage 8A files (hashes checked against `TEST_SHA256SUMS.txt` first), training data as the reference, and writes `errors.md`, `error_by_category.csv`, `degraded_errors.csv`, `error_groups.csv` and 9 figures.
- `tests/test_failures.py` — 3 tests on a finished synthetic 8A run (every error in exactly one group, category errors add up, refuses a changed 8A file).
- `notebooks/08b_failures.ipynb` + Stage 8B section of `full_project.ipynb` (all code inline).

## 1. The rule of this stage
No model is run on the test images and no test feature is computed. Errors come from `test_predictions.csv.gz`; spectra, SVM feature vectors, baseline contribution maps and pixels from `test_explain.npz`; Grad-CAM maps from `gradcam_test.npz`. If any 8A file changed since the run, the script stops.

## 2. Which CIFAR-10 category is an image? (8B.0)
CIFAKE does not ship a category column. File names end in " (k).jpg" (k = 2..10) or have no suffix, and every suffix occurs exactly 1,000 times per class in test — the pattern of the 10 CIFAR-10 classes. We read the suffix as the class index in CIFAR-10 order (no suffix = airplane, (10) = truck). This is an assumption about the dataset, so `fig_category_check.png` shows 8 training images per suffix and a person confirms the names (log) before they are used.

## 3. Cause groups (8B.2) — fixed before looking
Each clean error gets the first group that applies:
1. **fools_all** — all three models are wrong. Chance level = product of the other two models' error rates (what you would expect if errors were independent).
2. **texture** — a FAKE with less high-frequency energy than 75% of training fakes, or a REAL with more than 75% of training reals. High-frequency energy = mean of FFT rings 13–15, the band where Stage 4 found the biggest difference. Chance level 25%.
3. **colour** — mean HSV saturation outside the 5–95th percentile of training images of its class. Chance level 10%.
4. **category** — the image's category has a clearly higher error rate (Wilson 95% lower bound above the model's overall rate for that class).
5. **no_clear_cause** — honest remainder.
**Evidence = enrichment:** share among errors ÷ chance share. A flag that shows up in 25% of errors when 25% is expected by chance explains nothing. The guide: three well-evidenced groups beat six thin ones — groups with enrichment near 1 are reported as not supported.

## 4. Model-appropriate explanations (8B.1)
- **CNN:** Grad-CAM of the predicted class and of the true class (where did the network find evidence for its wrong answer, and was there evidence for the right one?). Grad-CAM is CNN-only.
- **SVM:** its 16-ring radial FFT profile against the training REAL/FAKE mean profiles, plus z-scores of the 3 residual and 4 GLCM features with the class means marked. If an error's profile sits on the other class's mean, the SVM had no chance; the 5A.4 ablation says which feature group carries most weight.
- **Baseline:** per-pixel contribution map (weights × standardised pixels; sums exactly to the logit) and the global weight map — it shows the baseline reacts to position and colour, not to artefacts.

## 5. Why random examples, not the worst ones
The 20 examples per model are drawn at random (seed 42) so they represent typical errors; picking the most confident errors would make the failure look more dramatic than it is. The group statistics use ALL clean errors, not only the 20.

## 6. Clean vs degraded errors
Kept separate (guide warning). Degraded errors are counts from the saved predictions: total, FAKE→REAL, REAL→FAKE, new errors (right on clean, wrong after the attack) and fixed ones. Explanations exist only for clean errors, because 8A saved explanation files for clean images only.

## 7. Wilson interval
For a rate k/n the Wilson interval stays inside [0, 1] and is reliable for small n and rates near 0 — better than p ± 1.96·√(p(1−p)/n). Each category has 2,000 test images (1,000 per class).

## Likely viva questions
1. *Did you run the models again for this?* — No; everything is read from the hashed 8A files.
2. *How do you know the category names?* — Section 2: suffix pattern + visual check of training images, recorded in the log.
3. *Isn't "texture" just a guess?* — It is a hypothesis with a measured test: enrichment over the 25% chance share, using a feature chosen from Stage 4 before seeing test errors.
4. *Are these label errors?* — We cannot verify the generation source, so images that fool all models are reported as "fools all", not as label noise (`errors.md` §6).
5. *Why is the CNN the reference seed and not all seeds?* — Grad-CAM exists for that seed only; seed-level accuracies are in Stage 8A.

## 8. Our actual results (run 2026-12-16; full text `results/errors_findings.md`)
| | Baseline | SVM | CNN (ref.) |
|---|---|---|---|
| Clean errors (FAKE→REAL / REAL→FAKE) | 6,516 (3,457 / 3,059) | 2,115 (959 / 1,156) | 1,305 (813 / 492) |
| Texture flag, FAKE→REAL / REAL→FAKE (25% by chance) | 26.3% / 23.3% | **53.0% / 48.5%** | **40.1% / 43.9%** |
| Fools all three (share of errors vs independence) | 3.9% / 3.6% (0.8 / 0.6%) | 14.1% / 9.6% (2.8 / 1.5%) | 16.6% / 22.6% (3.3 / 3.5%) |
| Colour flag (10% by chance) | 7.5% / 11.6% | 9.5% / 8.2% | 10.0% / 11.6% |

- **Main message:** the SVM and the CNN both treat fine detail (high-frequency energy) as the sign of FAKE. Smooth fakes pass as real; highly textured reals are flagged. The baseline does not measure texture, so its errors do not follow this pattern.
- **Same mechanism under attacks:** blur/resize remove detail → almost all errors become FAKE→REAL (SVM 9,372 of 9,438 at resize ×0.75); JPEG Q50 adds block artefacts → mostly REAL→FAKE (SVM 2,542 of 3,249; CNN 1,773 of 2,112).
- **Categories:** bird and ship hardest (SVM 16.5 / 16.6%, CNN 11.3 / 10.2%), frog easiest (3.4 / 2.5%); baseline uniformly 28–37%.
- **246 images fool all three models** — reported as hard images, not label noise (no generation records to check).
- **Colour is not a cause** (at chance for every model) — we say so instead of keeping a weak group.

Viva tip: the strongest single sentence of 8B is the error *direction* under attacks — it explains the robustness results of Stage 6/8A and the texture group with one mechanism.
