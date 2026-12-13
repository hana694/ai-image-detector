# Stage 5A — baseline and classical detector: what the code does and how to defend it

## What exists
- `src/eval/metrics.py` — the ONE metrics function for every model (accuracy, precision, recall, F1, ROC-AUC, confusion matrix) + `write_rows` for the result CSVs.
- `src/models/common.py` — the fixed 20k stratified train subsample, image loading, joblib save/load with SHA-256.
- `src/models/baseline.py` — logistic regression on raw pixels + `BaselineDetector`.
- `src/models/classical.py` — RBF SVM on the 23 Stage 3 features, C/gamma grid, feature-group ablation + `SVMDetector`.
- `src/models/train.py` — runs everything and writes `results/svm_grid.csv`, `feature_ablation.csv`, `baseline_grid.csv`, `val_results.csv`, `train_subsample_20k.idx`, `stage5a_models.json`; saves `baseline_logreg.joblib`, `svm_rbf.joblib`, `SHA256SUMS.txt` to Drive `weights/`.
- `tests/test_models.py` — 9 tests (hand-computed metrics, subsample, scaler-on-train, interface, save/load).
- `notebooks/05_models.ipynb` and the new Stage 5A section of `full_project.ipynb` (all code inline).

## 1. Why a baseline at all
Logistic regression on the 3,072 raw pixel values (32×32×3) uses **no image processing**. It answers: "how much of this task is solvable by a simple linear rule on pixels?" Every later claim ("frequency features help", "the CNN is better") is only meaningful relative to it. D8: logistic regression, not k-NN — it is fast, deterministic, gives probabilities, and k-NN on raw pixels mostly measures image similarity, not real/fake.
A linear model on pixels can only learn "pixel i bright → more fake". It cannot see *patterns* (edges, noise texture, frequency content) that do not sit at a fixed position, so we expect it to be weak. That is the point.

## 2. The SVM and its two hyper-parameters
- **RBF kernel**: similarity between two images = exp(−gamma · ‖x − x′‖²) on their 23-feature vectors. The SVM draws a curved boundary using the training points closest to it (support vectors).
- **C**: penalty for training mistakes. Large C → fits the training set harder (risk of overfitting); small C → smoother boundary that tolerates errors.
- **gamma**: how far one training point's influence reaches. Large gamma → very local, wiggly boundary (overfits); small gamma → smooth, almost linear boundary.
- Grid: C ∈ {1, 10, 100} × gamma ∈ {0.01, 0.03, 0.1} = 9 fits. The sklearn default `gamma='scale'` is 1/23 ≈ 0.043 for 23 standardised features, so the grid brackets it.
- Selection: highest **validation** accuracy, ties broken by ROC-AUC. If the best value sits at the edge of the grid (C = 100 or gamma = 0.1), the optimum may lie outside it — say so in the report.

## 3. Why the scaler is fitted on train only (the guide's viva question)
StandardScaler subtracts a mean and divides by a standard deviation **computed from data**. Those two numbers are part of the model, like the SVM weights.
1. **Leakage**: if the mean/std came from train + val, information about the validation images enters training, and the validation score becomes optimistic — it no longer measures performance on unseen images.
2. **Real use**: when the detector meets one new image (the demo, the test run), there is no "dataset" to compute statistics from; it must reuse the training statistics.
3. **Our code makes the mistake impossible**: the scaler is inside a `Pipeline(StandardScaler, SVC)`. `fit` computes mean/std on the training rows only; `predict` only *applies* them. `test_scaler_is_fitted_on_train_only` checks this.
Why scale at all: the RBF kernel uses Euclidean distance. Our raw features have very different ranges (FFT log energy ≈ 0.6, residual variance ≈ 0.003, GLCM contrast ≈ 15), so unscaled, GLCM contrast alone would decide every distance (guide's "careful of").

## 4. Why a fixed 20k subsample (D3)
Training an RBF SVM costs roughly O(n²) to O(n³) in the number of samples: 90k images would take roughly 20–90× longer than 20k. 20k (10k REAL + 10k FAKE, seed 42) is drawn once and saved in `results/train_subsample_20k.idx` (hash in `stage5a_models.json`), so anyone gets exactly the same images. The baseline is trained on the **same** 20k images, so the two models differ only in what they look at (pixels vs DIP features), not in how much data they saw. The CNN (5B) uses all 90k — say this when comparing.

## 5. Validation is for choosing, the test set is for reporting
Both grids pick their best setting by looking at validation scores, so the chosen model's validation score is slightly optimistic (we picked the luckiest of 9). That is exactly why the test set stays untouched until the single Stage 8A run: it gives the unbiased number.

## 6. Probabilities from an SVM
An SVM outputs a distance to the boundary (decision value), not a probability. The final model is refitted with `probability=True`: sklearn fits a sigmoid on the decision values (Platt scaling, using internal 5-fold cross-validation on the training data) to turn them into P(fake). We need P(fake) because every model must hand the same kind of output to the shared metrics and to Stage 6.
- During the grid search we use the decision value (threshold 0) — Platt scaling costs about 5× more and does not change the ranking.
- ROC-AUC is the same either way, because the sigmoid is monotonic (does not change the order of images).
- Known side effect: "P(fake) ≥ 0.5" can disagree with the SVM's own sign for a few images near the boundary, so the accuracy in `val_results.csv` may differ slightly from the grid row. Both are reported honestly.

## 7. The metrics (positive class = FAKE)
- **Accuracy** — share of correct predictions. Fine here because the classes are balanced (5k/5k in val).
- **Precision** — of the images we flagged as fake, how many are fake (false alarms lower it).
- **Recall** — of all fake images, how many we caught (misses lower it).
- **F1** — harmonic mean of precision and recall; low if either is low.
- **ROC-AUC** — probability that a random fake image gets a higher score than a random real one. Threshold-free; 0.5 = guessing, 1.0 = perfect ranking.
- **Confusion matrix** — tn, fp, fn, tp, the raw counts behind all of the above.
One function for all models (guide: "different metric code per model" is forbidden), so differences between models cannot come from different metric code.

## 8. Feature-group ablation (5A.4)
Same SVM protocol on four inputs: FFT only (16), residual only (3), GLCM only (4), all (23). Protocol: the tuned C, and `gamma='scale'` (= 1 / number of features), so gamma adapts to 16, 3, 4 or 23 inputs. It shows which DIP family carries the signal and whether they add up. Limitation: groups are not re-tuned individually, so small differences (< ~0.5 %) should not be over-interpreted. The "all" row can differ slightly from the tuned SVM for that reason.

## 9. Train vs validation (overfitting check)
`val_results.csv` also has a `train_sub20k` row per model. Large gap (train ≫ val) = the model memorised the training images. A small gap = it generalises.

## 10. The Detector interface (prepared for Stage 6)
`BaselineDetector` and `SVMDetector` have a `name` and `predict_proba(images)`: raw uint8 images (N, 32, 32, 3) in, P(fake) (N,) out. The SVM wrapper **recomputes the 23 features from the pixels every time**, never using the cache, so in Stage 6 a JPEG-compressed image gets JPEG-compressed features. The runner checks on 300 val images that the wrapper gives the same probabilities as the cached-feature path (difference ≈ 0).

## 11. Saving the models
Only plain scikit-learn Pipelines are saved with joblib (our own functions are not pickled), so a model saved from the notebook loads in the `src/` code and vice versa. A joblib file only loads reliably with the same scikit-learn version — it is pinned (1.6.1) and recorded in `stage5a_models.json`. The SHA-256 of each file is written to Drive `weights/SHA256SUMS.txt` and to git (`stage5a_models.json`); `load_detectors` refuses a file whose hash changed.

## 12. Our actual results (run on 2026-12-13, validation = 10,000 images)
| Model | Val acc | Precision | Recall | F1 | ROC-AUC | Train-sub acc |
|---|---|---|---|---|---|---|
| Baseline (logistic regression, pixels, C = 1.0) | 0.6725 | 0.6792 | 0.6538 | 0.6663 | 0.7354 | 0.7501 |
| SVM (RBF, 23 DIP features, C = 100, gamma = 0.01) | **0.8967** | 0.8884 | 0.9074 | 0.8978 | **0.9582** | 0.9105 |

- **DIP features matter:** the SVM beats the pixel baseline by **22.4 accuracy points** (AUC 0.958 vs 0.735) with the same 20k training images. The 23 numbers from FFT/residual/GLCM carry far more real-vs-fake information than 3,072 raw pixels for a simple model.
- **Baseline is above chance (67%):** pixel values alone carry some signal (probably colour/brightness statistics, matching the small DC difference in Stage 4), but a linear rule on pixels cannot see texture or frequency patterns. Its C grid is flat (0.668-0.673): regularisation does not help, the limit is the linear model on pixels.
- **SVM grid:** 8 of 9 settings give 0.886-0.897; only the most flexible one (C = 100, gamma = 0.1) drops to 0.862 (overfitting). Good settings lie on a diagonal (large C with small gamma ≈ small C with larger gamma): both control the same flexibility.
- **Best value at the edge of the grid** (largest C, smallest gamma). We did **not** extend the grid: the top settings differ by ≤ 0.4 points, about one standard error of a 10k-image accuracy (√(0.9·0.1/10000) ≈ 0.3 points), so the grid has reached a plateau and a bigger search would mostly fit validation noise. Say this if asked.
- **Ablation:** FFT only 0.785, residual only 0.784, GLCM only 0.800, all 0.884 (AUC 0.858 / 0.854 / 0.874 / 0.949). Each family alone is similar and moderate; **together they add ~8-10 points** → they capture complementary information. No single DIP family explains the detector. (Tuning C/gamma for all 23 features adds another 1.3 points: 0.884 → 0.897.)
- **Overfitting:** SVM train 0.911 vs val 0.897 (gap 1.4 points: generalises). Baseline 0.750 vs 0.673 (gap 7.8 points: it partly memorises pixel positions).
- **Recall > precision for the SVM** (0.907 vs 0.888): it catches slightly more fakes at the cost of slightly more false alarms on real images.
- **Context:** the paper's CNN reports 92.98% (test). Our classical SVM reaches 89.7% on **validation** with 23 hand-crafted features and 20k training images. This is not a test number, so do not compare it as final; the fair comparison comes in Stage 8A.
- Saved models (SHA-256 prefixes): baseline_logreg.joblib `025b231ff02a`, svm_rbf.joblib `fc92216b1648` (full hashes in `results/stage5a_models.json`). The detector check (wrapper vs cache path) gave a difference of 0 (SVM) and 1e-13 (baseline).

## Likely viva questions
1. *Why fit the scaler on train only?* — Section 3: leakage + real use; the pipeline enforces it.
2. *Why not train the SVM on all 90k?* — Section 4: cost grows at least quadratically; fixed, recorded 20k subsample.
3. *Isn't your validation accuracy optimistic?* — Yes, slightly, because we chose hyper-parameters on it; the test set (8A) gives the unbiased number.
4. *Why does accuracy suffice as the main metric?* — Balanced classes; we still report precision/recall/F1/AUC and the confusion matrix.
5. *What does gamma do?* — Reach of each training point; too large → memorises, too small → nearly linear.
6. *Why is logistic regression a fair baseline?* — Same training images, same metrics, its own C tuned on validation like the SVM; it is the simplest learned model on the raw input.
7. *If the baseline does surprisingly well, what does it mean?* — That pixel-level statistics (e.g. colour/brightness distributions) already separate the classes — a dataset property worth reporting, not a bug.
8. *How do you know the saved model is the one you evaluated?* — SHA-256 recorded at save time, checked at load time, and the reload check compares predictions.
