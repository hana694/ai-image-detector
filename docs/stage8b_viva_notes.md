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

## 8. Our actual results
(filled in after the run)
