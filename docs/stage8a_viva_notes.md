# Stage 8A — Code freeze and the single test run: what the code does and how to defend it

## What exists
- `src/eval/test_run.py` — THE test run (the only code that opens test images): freeze check, model loading with hashes, clean + 11 attacks, per-image predictions, Grad-CAM bundle, explanation bundle, hashes, lock.
- `src/eval/test_report.py` — figures and `results/tables.md` built only from the saved CSVs (no model, no image).
- `src/eval/robustness.py` — one change: `run_robustness(..., on_scores=...)` hands every per-image P(fake) to the caller. Validation behaviour unchanged.
- `tests/test_test_run.py` — 7 tests on a tiny synthetic dataset (end-to-end run, run-once lock, leftovers, missing model, changed split file, smoke mode, clean-git freeze).
- `notebooks/08a_test_run.ipynb` + Stage 8A section of `full_project.ipynb` (all code inline; the official cell needs `RUN_OFFICIAL_TEST = True`, so "Run all" can never start it).

## 1. Why there is exactly one test run
Every choice so far (features, SVM C/γ, CNN early stopping, the median seed, the attack list, the hypothesis) was made on train/validation. If we looked at test results and then changed anything, the test set would become a second validation set and its numbers would be optimistic. So: freeze first, run once, then only **read** the saved files. 8B, the demo, 10A and the report never evaluate the test images again.

## 2. How "once" is enforced
- **Freeze = a git commit.** The run refuses a working tree with uncommitted changes and records the commit hash (`test_run.json`, `TEST_RUN.lock`). Anyone can check out exactly the code that produced the numbers.
- **Lock file, written last.** `results/TEST_RUN.lock` exists only after every output is complete and hashed. A second call stops with "already happened".
- **Crash safety.** Everything is written first to a local staging folder and copied into `results/` and Drive only at the end. If Colab disconnects, nothing appears in `results/`; the next start wipes the staging folder **unopened** and the same frozen script runs again. That is still one official evaluation, because no number from the broken run was ever seen. If outputs exist without the lock (a disconnect during the final copy), the run stops; `discard_partial=True` deletes them unopened.
- **Code guards.** `load_images`, `iter_split`, `run_robustness` and `build_cache` refuse test files unless `allow_test=True`, which only this script passes.

## 3. What is checked before anything is scored
1. Validation numbers recorded (8A.1): `val_results.csv` has baseline, SVM and `cnn_reference`.
2. All five models load, each SHA-256 compared with its manifest (`stage5a_models.json`, `cnn_models.json`). An assert stops the run if any is missing — the guide's warning about a script that silently skips a model.
3. `data/splits/test.idx` has the SHA-256 written in README.md at Stage 2, and exactly 20,000 images (10,000 REAL, 10,000 FAKE) are opened.
4. GPU runtime (T4).

## 4. What is computed (all in one run)
- **Clean + 11 attacks** (the same `all_attacks()` and the same `run_robustness` as validation) for baseline, SVM and the 3 CNN seeds. Test features are computed **in memory** inside each detector and never cached.
- **CNN rows:** `cnn_seed0/1/2`, `cnn_reference` (= the reference seed's predictions copied, not a second run), `cnn_mean` and `cnn_std` (sample std, n−1, as in `cnn_val.csv`). D10: the CNN is reported as mean ± std.
- **Per-image predictions** `test_predictions.csv.gz`: model, attack, idx (line in `test.idx`), label, P(fake). Every metric can be recomputed from this file.
- **Grad-CAM** `gradcam_test.npz` (Drive): all misclassified clean test images of the reference CNN + 16 correct REAL + 16 correct FAKE (seed 42): pixels, P(fake), maps of the predicted and the true class (32×32, receptive-field aligned) and the native 13×13 map. Check: the Grad-CAM forward pass gives the same P(fake) as the scoring run (≤ 1e-4).
- **Explanation bundle** `test_explain.npz` (Drive): clean test images misclassified by any of baseline / SVM / reference CNN, with pixels, log spectrum, the SVM's 23 features, and the baseline's per-pixel contribution map. Check: contributions + intercept reproduce the baseline's P(fake).
- **Tables and figures** (`tables.md`, 4 `*_test.png`) from the CSVs; **hashes** of every output (`TEST_SHA256SUMS.txt`).

## 5. The baseline contribution map (8B uses it)
The baseline is StandardScaler + logistic regression: logit = b + Σᵢ wᵢ (xᵢ − μᵢ)/sᵢ. Each term wᵢ(xᵢ − μᵢ)/sᵢ is pixel i's exact share of the logit ("weights × pixels" after the scaler), so the 3,072 terms plus b add up to the logit. Positive = pushes towards FAKE.

## 6. The hypothesis verdict (pre-registered, HYPOTHESIS.md)
Falsified if SVM drop (clean → Q50) ≤ CNN drop (mean of 3 seeds). `tables.md` applies exactly this rule. Added and labelled as **supplementary**: a paired bootstrap over test images of the margin (SVM drop − CNN mean drop), 2,000 resamples, seed 42. Paired = the same resampled images for every model and both conditions. It shows how much of the margin could be image-sampling noise; it does not cover seed variation, which is shown by the 3 seed drops. On validation the margin was +0.57 points with a seed std of 0.97, so this matters.

## 7. What would invalidate this run (checklist)
- Any code, feature, hyper-parameter or threshold change after seeing a test number (then the test set is no longer unseen) — the commit in the lock shows what ran.
- Running the official cell a second time and keeping the "better" result — prevented by the lock.
- Opening or inspecting files from an interrupted run — they are deleted unopened.
- A model file that differs from the one validated — prevented by the SHA-256 checks.
- A different test list — prevented by the `test.idx` hash.
- Test features cached and reused for a degraded image — impossible: every detector recomputes features from the (degraded) pixels.
- Selecting what to report after looking (e.g. dropping an attack, changing the hypothesis rule) — all 12 conditions and the pre-registered rule are fixed in code.

## Likely viva questions
1. *Why not just run the test set to check the code works?* — That is already a test evaluation. The smoke test runs the identical code on validation and must reproduce the recorded validation numbers exactly.
2. *What if Colab disconnected halfway?* — Section 2: staging folder, unopened deletion, same script again.
3. *Why are the CNN numbers mean ± std?* — D10: 3 seeds; one seed could be lucky. The reference seed is shown too, and it is the one used for Grad-CAM.
4. *Why are the .npz files in Drive and not in git?* — Decision H1: they are tens of MB; git keeps their hashes (`TEST_SHA256SUMS.txt`), so any copy can be verified.
5. *Is the bootstrap part of the hypothesis test?* — No. The verdict uses only the pre-registered rule; the bootstrap is reported as context.
6. *Could GPU vs CPU change the result?* — The CNN can differ in the last float digits; the run records the device, and the predictions file is the reference from now on.
7. *Why test − validation per model in Table 1?* — Validation was used for choices (C/γ, early stopping, median seed), so it is slightly optimistic; the gap shows by how much.

## 8. Our actual results (official run 2026-12-16, commit bb0c2e8, Colab Tesla T4, 13.2 min, 20,000 test images)
| Model | Clean test acc. | Validation acc. | Test − val. | JPEG Q50 acc. | Drop clean→Q50 |
|---|---|---|---|---|---|
| Baseline (pixels) | 67.42 | 67.25 | +0.17 | 65.43 | 1.99 |
| SVM (DIP features) | 89.42 | 89.67 | −0.25 | 83.76 | 5.67 |
| CNN mean ± std (3 seeds) | 93.47 ± 0.06 | 93.85 | −0.38 | 88.41 ± 1.04 | 5.06 ± 1.06 |

(Drops are exact values from the per-image predictions; `tables.md` Table 4 shows 5.66 / 5.06 ± 1.07 because it subtracts 4-decimal accuracies. Same verdict.)

- **Smoke test first:** the identical code on validation reproduced every recorded validation number (6 checks OK).
- **Reproduction (D9):** CNN 93.47 ± 0.06% vs the paper's 92.98% → +0.49 points → reproduced.
- **Validation was not over-used:** every model is within 0.5 points of its validation accuracy.
- **Hypothesis:** SVM drops 5.67, CNN 5.06 ± 1.06 (seeds 4.03 / 6.16 / 4.98) → by the pre-registered rule the prediction is **supported**. Honest size: the margin is 0.6 points; the image bootstrap interval [+0.06, +1.13] just excludes 0, but the margin is smaller than the seed std and one seed drops more than the SVM. Say: "the SVM loses slightly more under strong JPEG; the difference is small and within seed variation".
- **Research question:** No — the SVM never stays more accurate; the CNN is 3.9–4.7 points ahead at every JPEG quality.
- **Other degradations:** resize and blur push the SVM to chance (≈ 50.7–52.8%) and the CNN to 63–67% (77% at blur 0.5); noise barely affects SVM and CNN but hurts the pixel baseline (59.6% at σ = 5). JPEG ≥ Q75 changes nothing because the files already are Q75.
- **Files for later stages:** Grad-CAM for 1,337 test images (all 1,305 reference-CNN errors + 32 correct), explanation bundle for 8,211 images misclassified by at least one model.

Viva tip: lead with the pre-registered rule and its verdict, then immediately give the size and the seed caveat — examiners trust a small honest effect more than a big claim.
