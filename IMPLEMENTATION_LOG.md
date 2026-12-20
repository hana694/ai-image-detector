# Implementation log

Who wrote each component, the test that proves it, and every decision or deviation.
AI-assistant use is declared here (D24): code drafted with Claude, reviewed and run by the owner in Colab.
Environment: Google Colab CPU runtime, Python 3.13; code on GitHub (hana694/ai-image-detector), data and caches in the shared Drive folder `ai-image-detector-shared/`.

| Date | Stage | Component | Author | Test / evidence | Commit |
|---|---|---|---|---|---|
| 2026-12-13 | Setup | .gitignore, src/seeds.py, src/check_env.py, tools/pin_requirements.py, requirements.txt, notebooks/00_start.ipynb | Hana (Claude-assisted) | check_env: 13/13 pins match; seed fingerprint identical on re-run; tests pass | 1c41e3e |
| 2026-12-13 | 1 | src/data.py, src/data_stats.py, src/format_check.py | Hana (Claude-assisted) | tests/test_data.py (8); outputs below | b3ebd0e |
| 2026-12-13 | 2 | src/split.py, data/splits/*.idx, README hashes, HYPOTHESIS.md | Hana (Claude-assisted) | tests/test_split.py (8) | b5823bf, 2513015 |
| 2026-12-13 | 3 | src/preprocess.py, src/features/{fft,residual,texture,build}.py | Hana (Claude-assisted) | tests/test_features.py (12) | b5c8e3b, 83f89ba |
| 2026-12-13 | 4 | src/analysis/frequency.py, results/fig_*.png, frequency_stats.csv, frequency_findings.md | Hana (Claude-assisted) | tests/test_analysis.py (2); findings checked against the figures | b5a6ca5 |
| 2026-12-13 | 5A | src/eval/metrics.py, src/models/{common,baseline,classical,train}.py, results/{svm_grid,feature_ablation,baseline_grid,val_results}.csv, stage5a_models.json; Drive weights/ | Hana (Claude-assisted) | tests/test_models.py (9); detector check + reload check in the run | ee111d5 |
| 2026-12-13 | 6 (6.1-6.5) | src/attacks.py, src/eval/robustness.py, results/val_robustness.csv, results/fig_jpeg_curve.png, fig_robustness_{resize,blur,noise}.png | Hana (Claude-assisted) | tests/test_robustness.py (9); run sanity checks (clean = 5A exactly; Q100 within 0.3 points) | 8b98bc9 |
| 2026-12-13 | 10B.2 draft | report/sec_experiments.tex (+ draft_10B2.tex wrapper, draft refs.bib), tools/report_numbers.py -> report/numbers.tex, numbers_list.md | Hana (Claude-assisted) | compiles; every number is a macro generated from results/ (missing = red ??) | see git log ("10B.2") |
| 2026-12-13 | Docs | docs/stage1-4_viva_notes.md; notebooks 01-04 + full_project.ipynb with all code inline (generated from src/) | Hana (Claude-assisted) | full_project.ipynb "Run all" succeeded in Colab | 1dede65, fb1bbd3 + merge |
| 2026-12-13 | P2-1 | Handoff 1 acceptance + cross-review of Stages 3, 5A, 6 (IMPLEMENTATION_LOG.md) | Habiba (Claude-assisted) | tools/check_handoff1.py 26/26 on a fresh T4 runtime; fingerprint identical; Q7 check 0/10,000 disagree | see git log ("P2-1") |
| 2026-12-13 | 5B (code) | docs/paper_settings.md, src/models/cnn.py (CifakeCNN + CNNDetector), src/train.py, tests/test_cnn.py, tools/make_notebooks.py -> notebooks/05b_cnn.ipynb + full_project.ipynb, docs/stage5b_viva_notes.md | Habiba (Claude-assisted) | tests/test_cnn.py (10), 58 tests pass on T4; smoke run on T4 (2k/1k images, 2 epochs) | see git log ("Stage 5B code") |
| 2026-12-13 | 5B (run) | results/cnn_val.csv, cnn_history.csv, cnn_models.json, fig_cnn_training.png, val_results.csv (+cnn_reference); Drive weights/cnn_seed{0,1,2}.pt + SHA256SUMS.txt; docs/stage5b_viva_notes.md results | Habiba (Claude-assisted) | 3 seeds on a Colab T4; reloaded reference = seed row exactly; report/numbers.tex regenerated | see git log ("Stage 5B results") |
| 2026-12-13 | 7 | src/explain/gradcam.py, tests/test_gradcam.py, results/fig_gradcam.png, fig_gradcam_mean.png, gradcam_stats.csv, gradcam_selection.csv, gradcam_findings.md, notebooks/07_gradcam.ipynb + full_project.ipynb, docs/stage7_viva_notes.md | Habiba (Claude-assisted) | tests/test_gradcam.py (5; incl. agreement with torch.autograd.grad to 1e-5); 63 tests pass; run on T4, model accuracy = cnn_reference | see git log ("Stage 7") |
| 2026-12-13 | 6.6 | src/eval/robustness.py (one line in main() + seed_drops_main/hypothesis_preview, agreed P2-1 Q8), tests/test_stage6_6.py, results/val_robustness.csv + 4 figures (3 models), results/val_robustness_cnn_seeds.csv, notebooks/06_robustness.ipynb + full_project.ipynb, docs/stage6_6_viva_notes.md | Habiba (Claude-assisted) | tests/test_stage6_6.py (2), 65 tests pass; both sanity lines OK for 3 models; seed clean rows = cnn_val.csv | see git log ("Stage 6.6") |
| 2026-12-13 | 10B.1 draft (P2-5) | report/sec_related_methods.tex, report/refs.bib (final, 8 entries), report/draft_10B1.tex, tools/report_numbers.py (+cnn_val, cnn_models, gradcam_stats, CNN seed robustness, paper constants) -> report/numbers.tex, numbers_list.md; tests/test_report_numbers.py; docs/stage10b1_viva_notes.md | Habiba (Claude-assisted) | tests/test_report_numbers.py (5); full suite 70 passed; report_numbers 504 numbers; draft_10B1.tex compiles with 0 undefined refs/citations (only the 5 test@ keys of 10B.2 show ??) | see git log ("P2-5") |
| 2026-12-13 | Handoff 2 | tools/check_handoff2.py, docs/handoff2.md | Habiba (Claude-assisted) | check_handoff2.py on a fresh T4 runtime (result in Handoff 2 records) | see git log ("Handoff 2") |

Full test suite: 48 tests (8 data + 8 split + 12 features + 2 analysis + 9 models + 9 robustness), all passing on 2026-12-13.

## Setup records
- requirements.txt generated once on a fresh Colab runtime by tools/pin_requirements.py; every package pinned with `==` (numpy 2.4.6, opencv-python 5.1.0.95, scipy 1.16.3, scikit-image 0.25.2, scikit-learn 1.6.1, torch 2.14.1, torchvision 0.29.1, matplotlib 3.10.0, pandas 2.2.3, gradio 6.33.0, pillow 13.0.0, kaggle 2.0.2, pytest 9.2.0).
- Smoke test (Setup step 6): seed fingerprint `python=0.6394267985 numpy=0.3745401188 torch=0.8822692633`; 8 tests passed at that point. Habiba reproduced the identical fingerprint on 2026-12-13 (fresh T4 runtime, see P2-1 records).
- Kaggle authentication: new API token (`KGAT_...`) in Colab Secrets as `KAGGLE_API_TOKEN`; no kaggle.json. Secrets: GITHUB_TOKEN, KAGGLE_API_TOKEN.

## Stage 1 records — data acquisition and verification
- **1.1 Dataset zip:** `data/cifake.zip` in the shared Drive folder, 109.6 MB, SHA-256 `1839206c1462371f5c885eda1660b448ea7abf52ee81fcc71e5e4651a4a11389`. Kaggle dataset `birdy654/cifake-real-and-ai-generated-synthetic-images` (Kaggle CLI 2.0.2). Licence: Kaggle lists "other"; licence text from the dataset page: TODO.
- **1.1b Folder tree:** `cifake/{train,test}/{REAL,FAKE}`, no wrapper folder, all files `.jpg`.
- **1.2 Counts:** train REAL 50,000 / FAKE 50,000; test REAL 10,000 / FAKE 10,000 (results/data_stats.csv). Test files counted from names only, never opened.
- **1.4 Sample grid:** results/fig_samples.png (train only, seed 42).
- **1.5 File-format finding (100 REAL + 100 FAKE train files, seed 42):** both classes JPEG, 32x32, RGB, estimated quality 75 with an exact IJG table match for all 200 files, 4:2:0 chroma subsampling; mean size 924 B (REAL) vs 933 B (FAKE). VERDICT: both classes share one format/quality/subsampling -> no compression shortcut between classes. Consequence for Stage 6: the clean images are already JPEG Q75, so re-compression at Q95/Q90 is expected to change little; Q50 is the first level harsher than the original compression.

## Stage 2 records — splits and pre-registration
- Stratified 90/10 split of CIFAKE train, seed 42 (`src/split.py`); CIFAKE's own test set kept whole and only listed.
- `.idx` format: one line per image, `relative/path<TAB>label`.
- Sizes and SHA-256 (also in README.md):
  - train.idx: 90,000 (45,000 / 45,000) `449802414daffea72fef33ef4c4f59fd759dccd7ad3ebde6b1ca97b7c05e11ed`
  - val.idx: 10,000 (5,000 / 5,000) `b378a37add35e24513c7a266a3dd5f55f214ca6ae55c6a253e3c9adf8345f4be`
  - test.idx: 20,000 (10,000 / 10,000) `e98e00e5a7219bd7a92efcdaede16ee71b292198d381dcaea2e6db19e935d87c`
- tests/test_split.py: no image in two splits, sizes/balance, folder origin, labels, hashes match README (all pass). The split script refuses to regenerate existing files.
- HYPOTHESIS.md committed before any model result (2513015). Falsification rule: the prediction fails if the SVM's accuracy drop from clean to JPEG quality 50 is smaller than or equal to the CNN's drop (CNN = mean over 3 seeds).

## Stage 3 records — preprocessing and features
- Decisions: grayscale BT.601 on RGB input, /255 (D2); FFT radial profile = 16 full rings (corner frequencies r >= 16 excluded); residual = gray - 3x3 median (reflect border), kurtosis = 0 if variance = 0; GLCM quantised to 32 levels, distance 1, 4 angles averaged. 23 features in total (16 FFT + 3 residual + 4 GLCM).
- Caches in Drive `cache/features/`: train (90000, 23) and val (10000, 23) + labels + meta with the .idx SHA-256. No test cache (build refuses split="test"). Build time 372 s + 42 s.
- First look (train means, not a model result): FAKE has higher high-frequency energy (fft_r15 0.72 vs 0.58), residual variance (0.0033 vs 0.0022) and GLCM contrast (17.2 vs 12.5) than REAL; opposite of our first visual guess.

## Stage 4 records — frequency analysis (train only)
- 5,000 REAL + 5,000 FAKE training images, seed 42; effect size = Cohen's d per radial ring.
- Grayscale image: difference grows with frequency; largest at k = 14-15 (d = +0.87, +0.95; FAKE more energy); ~0 at k = 2-4; slightly reversed at k = 1 (d = -0.15) and DC (d = -0.28).
- Noise residual: FAKE more energy at every ring (d = +0.35 to +0.85, largest at k = 15).
- Difference maps: not isotropic; excess FAKE energy concentrated at high vertical frequencies near the vertical axis (row-to-row detail). No peaks at multiples of 4 cycles/image -> the shared 8x8 JPEG grid cancels out.
- Effects are moderate (d < 1): no single frequency separates the classes. The radial average dilutes the directional signal; separate horizontal/vertical profiles are a possible ablation (Stage 5A). Hypothesis (untested): resizing of high-resolution Stable Diffusion outputs to 32x32 vs smoothed downsampling of CIFAR-10.
- Full text: results/frequency_findings.md.

## Stage 5A records — baseline and classical detector (train/val only)
- Training data for BOTH models: fixed stratified subsample of train, 20,000 images (10k/10k), seed 42 (D3) -> results/train_subsample_20k.idx (SHA-256 in results/stage5a_models.json). Validation: all 10,000 val images. No test data used.
- Baseline (D8): Pipeline(StandardScaler, LogisticRegression) on 3,072 raw pixel values in [0, 1]; C grid {0.001, 0.01, 0.1, 1} on validation -> C = 1.0 (grid flat, 0.668-0.673).
- SVM: Pipeline(StandardScaler, SVC RBF) on the 23 cached features; scaler fitted on training rows only (inside the pipeline). Grid C {1, 10, 100} x gamma {0.01, 0.03, 0.1}, selected by validation accuracy (ties: AUC) -> C = 100, gamma = 0.01 (val 0.8967). Best value at the grid edge; not extended because the top settings differ by <= 0.4 points (~1 standard error). Final model refitted with probability=True (Platt scaling) so it outputs P(fake).
- Validation results (threshold 0.5 on P(fake), positive = FAKE; results/val_results.csv):
  - Baseline: acc 0.6725, precision 0.6792, recall 0.6538, F1 0.6663, ROC-AUC 0.7354 (train subsample acc 0.7501).
  - SVM: acc 0.8967, precision 0.8884, recall 0.9074, F1 0.8978, ROC-AUC 0.9582 (train subsample acc 0.9105).
- Feature-group ablation (tuned C, gamma = 'scale'; results/feature_ablation.csv): FFT only 0.7851, residual only 0.7842, GLCM only 0.8001, all 0.8838 -> the three families are complementary.
- Models saved to Drive weights/: baseline_logreg.joblib (025b231ff02a...), svm_rbf.joblib (fc92216b1648...); full SHA-256 in weights/SHA256SUMS.txt and results/stage5a_models.json; reload verified (identical predictions). Detector interface (name + predict_proba(uint8 images) -> P(fake)) ready for Stage 6; wrapper vs cached-feature path difference 0 (SVM), 1e-13 (baseline).

## Stage 6 records — robustness engine (validation only, 6.1-6.5)
- Attacks (src/attacks.py): JPEG Q100/95/90/75/50 (Pillow, in memory, 4:2:0; Q100 added for the 6.3 check), resize x0.75/x0.5 (area down, bilinear up), Gaussian blur sigma 0.5/1 px (OpenCV), Gaussian noise sigma 2/5 grey levels (seed 1234).
- Runner (src/eval/robustness.py): Detector interface only; every detector recomputes its input from the degraded pixels (no cached features). All 10,000 val images, both Stage 5A models; writes results/val_robustness.csv (metrics, drop vs clean, PSNR RGB + luma) and 4 figures.
- Sanity checks on the real run: clean row = Stage 5A val accuracy exactly (baseline 0.6725, SVM 0.8967); JPEG Q100 vs clean |diff| 0.0024 (baseline), 0.0006 (SVM).
- Accuracy (%) baseline / SVM: clean 67.25 / 89.67; Q100 67.01 / 89.73; Q95 67.58 / 89.62; Q90 67.36 / 89.36; Q75 67.31 / 89.76; Q50 65.58 / 83.84; resize x0.75 63.19 / 52.85; resize x0.5 62.96 / 50.72; blur 0.5 66.62 / 62.73; blur 1.0 62.72 / 50.83; noise 2 63.69 / 89.57; noise 5 58.71 / 88.40.
- Findings: re-encoding at Q>=75 changes nothing (images already Q75; Q75 re-encode PSNR 47.1 dB > Q90 40.8 dB, near-idempotent); first real effect at Q50 (SVM -5.83 points, baseline -1.67); low-pass attacks (resize, blur) push the SVM to chance; noise affects the SVM little (-1.27) but the baseline more (-8.54). SVM failure modes (precision/recall): resize/blur -> FAKE recall 0.03-0.26 (almost everything called REAL); JPEG Q50 -> recall 0.929, precision 0.786 (real images falsely flagged FAKE). SVM clean->Q50 drop 5.83 points is the value compared with the CNN's drop for HYPOTHESIS.md after Stage 6.6.

## P2-1 records — Handoff 1 acceptance and cross-review of Hana's code (Habiba)
- Handoff 1 check on a fresh Colab runtime (2026-12-13, T4 GPU 15,360 MiB, Python 3.13.18, torch 2.14.1+cu130 / CUDA 13.0, commit dd36966): `HANDOFF 1: 26/26 checks passed - READY for Habiba`; pytest 48 passed; seed fingerprint `python=0.6394267985 numpy=0.3745401188 torch=0.8822692633` (identical to Hana's); baseline and SVM reproduce val_results.csv (0.6725, 0.8967).
- Read: Stage 3 (src/preprocess.py, src/features/*), Stage 5A (src/eval/metrics.py, src/models/*), Stage 6 (src/attacks.py, src/eval/robustness.py incl. the Detector interface).
- Questions (Habiba) and answers (Hana):
  - **Q1 FFT rings r >= 16 dropped (incl. the Nyquist row/column, 231 of 1,024 coefficients).** Deliberate (only complete rings). Stage 4's strongest residual difference lies on the excluded vertical Nyquist row, so the 23 features miss it. Features stay frozen (5A, 6, 10B.2 built on them); stated as a limitation in the report, linked to "radial average dilutes the directional signal". Optional validation-only ablation (r <= 16 or horizontal/vertical profiles) in the bonus window; never replaces the frozen SVM.
  - **Q2 No window before the FFT (border leakage along the axes).** Fair for both classes, but the class difference near the vertical axis may partly come from different border discontinuities. Caveat sentence to be added to frequency_findings.md and the report; features unchanged. Optional Hann-windowed difference map in the bonus window.
  - **Q3 res_mean near 0.** Kept because the guide's residual set is mean/variance/kurtosis; carries little information, costs nothing in the standardised SVM. No change.
  - **Q4 Grayscale only (D2) vs RGB CNN.** The report states colour as a confound of the SVM-vs-CNN comparison (different inputs as well as models), not only as an explanation.
  - **Q5 Selection and reporting on the same validation set.** One sentence in the report for all models (SVM grid, CNN early stopping, median seed): validation numbers are slightly optimistic; Stage 8A test numbers are the unbiased ones. Hana's 10B.2 covers the SVM, Habiba's 10B.1 the CNN.
  - **Q6 SVM 20k vs CNN 90k training images.** Limitation when comparing accuracies; the hypothesis compares drops, which is less sensitive; the report says so.
  - **Q7 Platt rule (P >= 0.5) vs decision value (>= 0).** Checked on validation (cached features, saved svm_rbf.joblib): 0 of 10,000 images disagree; accuracy 0.8967 (decision >= 0) vs 0.8967 (P >= 0.5). Every reported number uses the P >= 0.5 rule.
  - **Q8 Hypothesis needs the CNN drop as a mean over 3 seeds.** Agreed: in 6.6 the two other seeds also run through run_robustness (all attacks) as `cnn_seed{s}`, written to a separate results/val_robustness_cnn_seeds.csv; val_robustness.csv and the 4 figures keep 3 models (baseline, SVM, cnn_reference). The hypothesis uses the mean of the 3 seeds' clean->Q50 drops; same at 8A on test. Approved change to robustness.py: append CNNDetector in main() + a small separate entry point for the seed file.
  - **Q9 Order 5B -> 6.6; "exactly".** Exactly = equal at 4 decimals (as the code compares). cnn_reference row written to val_results.csv in 5B.4 first; identical predictions via model.eval(), torch.no_grad(), same normalisation and batch size, cuDNN deterministic (set_seed).
  - **Q10 Test-guard gap (load_split("test") + common.load_images opened test pixels).** Hana will add the guard to src/models/common.load_images (allow_test=True only in Stage 8A) with a new test; not yet in the repo at the time of this entry. Habiba's CNN code keeps its own split="test" refusal as well.
  - **H1 .gitignore blocks *.npz.** Intended. At 8A (Hana): large test arrays go to Drive results_8a/ with SHA-256 in results/TEST_SHA256SUMS.txt; small files only via an explicit exception added at 8A. No change now.
  - **H2 Kaggle licence text.** Still open; Hana adds it to Stage 1 records before 10C.
  - **H3 Two train.py files.** CNN trainer = src/train.py (as in the guide), docstring points to src/models/train.py (= Stage 5A runner).
- Outcome: Handoff 1 accepted; Phase 2 continues with Stage 5B.

## Stage 5B records — reproduction of the CIFAKE CNN (Habiba, train/val only)
- Network (decision 2026-12-13, Habiba): the one behind the paper's 92.98% (Table 2, abstract): Rescale /255 -> Conv2D 128 3x3 valid + ReLU -> MaxPool 2x2 -> Conv2D 128 3x3 valid + ReLU -> MaxPool 2x2 -> Flatten (4,608) -> Dense 1 (logit; sigmoid = P(fake)); 155,777 parameters. Not the Figure 5 network (2 x Conv32 + Dense 64, 93.55% in Table 7), which the paper does not link to 92.98%. Details: docs/paper_settings.md.
- Stated by the paper: 2 conv layers x 128 filters, ReLU, stride 1, no padding, max pooling, flatten, single sigmoid output, binary cross-entropy, TensorFlow, seeds = 1.
- ASSUMED (unstated; Keras defaults set explicitly in PyTorch): kernel 3x3; pool 2x2; rescale 1/255 (no mean/std); Adam lr 0.001, beta1 0.9, beta2 0.999, eps 1e-7 (PyTorch default eps 1e-8 overridden); Glorot-uniform weights, zero biases (PyTorch default Kaiming replaced); batch size 32; epochs: early stopping on validation loss, patience 5, max 50, best-epoch weights kept; threshold 0.5; no dropout/batch norm/augmentation/weight decay. Labels FAKE = 1 (paper FAKE = 0; equivalent for one sigmoid unit).
- Deviations: PyTorch instead of TensorFlow (D1); 90,000 training images (paper 100,000) because 10,000 are our validation split; 3 seeds (0, 1, 2) instead of seed 1 only (D10).
- Determinism: set_seed(seed) before building the network, cuDNN deterministic, torch.use_deterministic_algorithms(warn_only); epoch order = f(seed, epoch); checkpoint to Drive weights/checkpoints/cnn_seed{s}_last.pt after every epoch (resume tested: interrupted + resumed = uninterrupted).
- Run (2026-12-13, Colab T4, torch 2.14.1+cu130, commit bdb0504): about 11 s/epoch; early stopping after 12 / 13 / 13 epochs, best epochs 7 / 8 / 8, best val loss 0.1627 / 0.1680 / 0.1662.
- Validation results (threshold 0.5, positive = FAKE; results/cnn_val.csv): seed 0 acc 0.9394 prec 0.9486 rec 0.9292 F1 0.9388 AUC 0.9844; seed 1 0.9397 / 0.9347 / 0.9454 / 0.9400 / 0.9845; seed 2 0.9363 / 0.9457 / 0.9258 / 0.9356 / 0.9841; mean ± std (n-1) acc 0.9385 ± 0.0019, prec 0.9430 ± 0.0073, rec 0.9335 ± 0.0105, F1 0.9381 ± 0.0023, AUC 0.9843 ± 0.0002.
- Reference checkpoint (D10, median val accuracy): **seed 0** = Drive weights/cnn_seed0.pt; row `cnn_reference` (split val) added to results/val_results.csv via CNNDetector after reloading the file (identical to the seed-0 row).
- Weights (Drive weights/, SHA-256 also in SHA256SUMS.txt and results/cnn_models.json): cnn_seed0.pt acf7ce9c864412532c7cd569915b83c5ec3211331b0db02b59e58058706b0649; cnn_seed1.pt dd06f23cd1f3dcdfd5e4c911c7ef0d0ce41b49f5438e107d4c3b112b488bb9c5; cnn_seed2.pt 8758f4154411015082a9a172344aea4cc16afea1d5c6e565b5b168709818b13d.
- **5B.5:** CNN mean validation accuracy 93.85 ± 0.19% vs the paper's 92.98% (+0.87 points) -> **reproduced (D9: within 3 points)**. Caveats: validation number (epoch and reference seed chosen on validation, slightly optimistic); the paper does not say whether 92.98% is validation or test; unstated settings assumed as listed above. Compared again on test in Stage 8A.
- Observations: precision > recall for 2 of 3 seeds and in the paper (0.948 / 0.909); training accuracy reaches ~96.7% while validation loss is lowest at epochs 7-8 -> early stopping prevents over-fitting; validation accuracy varies by up to 3 points between neighbouring epochs. Validation preview vs Stage 5A: CNN reference 93.94% (AUC 0.984) vs SVM 89.67% (AUC 0.958) vs baseline 67.25%.

## Stage 7 records — Grad-CAM (Habiba, validation only)
- Model: reference checkpoint (seed 0, D10), loaded with SHA-256 check; accuracy on the 10,000 val images 0.9394 (= cnn_reference).
- Method (7.1): hand-written Grad-CAM; forward hook on CifakeCNN.gradcam_layer (ReLU after conv 2, 128 x 13 x 13) + tensor hook for its gradient; alpha_k = spatial mean of the gradient; CAM = ReLU(sum alpha_k A_k); bilinear upsampling to 32x32; each map divided by its maximum. Class score = LOGIT (FAKE = z, REAL = -z), never the probability. Hooks removed after every call. Grid: predicted class; per-class means: true class.
- 7.2 results/fig_gradcam.png: 16 correct REAL, 16 correct FAKE, 16 misclassified (8 real->fake, 8 fake->real), random with seed 42 (results/gradcam_selection.csv).
- 7.3 results/fig_gradcam_mean.png: mean maps per true class over all val images, 32x32 and native 13x13, plus FAKE - REAL.
- Statistics (results/gradcam_stats.csv; centre share = CAM mass in the central 16x16, 0.25 = even): all REAL 0.257, all FAKE 0.271 (true class); correct REAL 0.256, correct FAKE 0.274; real->fake n 252, fake->real n 354; 0 empty true-class maps (also for misclassified images).
- 7.4 findings (results/gradcam_findings.md): maps sparse and local, often on edges; REAL evidence diffuse and strongest at the top border / top-left corner; FAKE evidence concentrated and away from the outer border. Agrees with the paper's contrast (real: most of the image useful; fake: select regions); only partly supports its "background imperfections" claim (FAKE evidence slightly more central, no object masks to test it). Limits: 13x13 resolution (cell ~2.5 px, receptive field 8x8), Grad-CAM is not causal, one model, validation only (test Grad-CAM in 8A).
- Correction during the stage: the viva notes first predicted empty true-class maps for misclassified images; the run showed 0 empty maps, the notes were corrected.

## Stage 6.6 records — CNN in the robustness runner (Habiba, validation only)
- Change to src/eval/robustness.py: main() -> `detectors = list(load_detectors(weights_dir)) + [load_cnn_detector(weights_dir, RESULTS)]` (pre-agreed one line; reference CNN = seed 0, SHA-256 checked). Added seed_drops_main() + hypothesis_preview() (agreed with Hana in P2-1 Q8), run with `python -m src.eval.robustness --cnn-seeds` -> results/val_robustness_cnn_seeds.csv (cnn_seed0/1/2, all attacks). Attacks, interface, metrics, sanity checks, figure code unchanged.
- Notebooks: 6.6 cells in 06_robustness.ipynb (regenerated; it also drops the stale 4-line check_env docstring paragraph that is no longer in src/check_env.py); in full_project.ipynb Stage 5B now precedes Stage 6 (the runner needs the CNN).
- Run (2026-12-13, Colab T4): sanity (a) clean = Stage 5A/5B val accuracy exactly: baseline 0.6725, SVM 0.8967, cnn_reference 0.9394 (OK); (b) JPEG Q100 vs clean |diff| 0.0024 / 0.0006 / 0.0013 (OK); seed clean rows = cnn_val.csv (0.9394 / 0.9397 / 0.9363, OK).
- Accuracy (%) baseline / SVM / CNN reference: clean 67.25 / 89.67 / 93.94; Q100 67.01 / 89.73 / 93.81; Q95 67.58 / 89.62 / 93.76; Q90 67.36 / 89.36 / 93.75; Q75 67.31 / 89.76 / 93.86; Q50 65.58 / 83.84 / 89.48; resize x0.75 63.19 / 52.85 / 67.34; resize x0.5 62.96 / 50.72 / 63.23; blur 0.5 66.62 / 62.73 / 77.58; blur 1.0 62.72 / 50.83 / 63.32; noise 2 63.69 / 89.57 / 93.67; noise 5 58.71 / 88.40 / 93.18.
- CNN seeds clean -> Q50: seed 0 93.94 -> 89.48 (drop 4.46), seed 1 93.97 -> 87.63 (6.34), seed 2 93.63 -> 88.64 (4.99); mean drop 5.26 ± 0.97 points (std n-1).
- **Hypothesis preview (validation, not the official answer):** SVM clean->Q50 drop 5.83 points vs CNN mean 5.26 ± 0.97 -> prediction "SVM loses accuracy faster" **supported by the pre-registered rule** (5.83 > 5.26), **but the margin (0.57 points) is smaller than the CNN seed spread (0.97) and seed 1 (6.34) drops more than the SVM**, so the validation evidence is weak: both models lose a similar amount at Q50. Official answer: Stage 8A test run.
- Findings: JPEG >= Q75 changes no model (images already Q75); low-pass attacks hurt both learned models most, the SVM to chance (50.7-52.9%) and the CNN to 63-67%; noise barely affects SVM and CNN; the CNN is the most accurate model under every attack.

## 10B.1 draft records (P2-5, Habiba)
- Related work (Frank et al. ICML 2020, Corvi et al. ICASSP 2023, CIFAKE) and methods (reproduced CNN with a stated/assumed settings table, Grad-CAM equation and protocol, CNN in the robustness runner) written in report/sec_related_methods.tex with validation numbers only. It refers to 10B.2 for split, metrics, baseline, features and SVM instead of repeating them.
- refs.bib is now final: 8 entries, every field checked on 2026-12-13 against the publisher's or authors' record (source written above each entry). Added pages/DOIs to Hana's 3 entries (keys unchanged) and 5 new entries: Selvaraju (Grad-CAM, ICCV 2017), Krizhevsky (CIFAR-10 tech report, single author), Rombach (latent diffusion, CVPR 2022), Kingma & Ba (Adam, ICLR 2015), Glorot & Bengio (AISTATS 2010). No citation added without a checked source.
- tools/report_numbers.py extended (309 -> 504 numbers): cnnval@{s0,s1,s2,mean,std}@..., cnnval@gap, cnn@{params,refseed,batch,lr,eps,patience,maxepochs,nseeds}, gc@<group>@..., robseed@{s0,s1,s2,mean,std}@<attack>@{acc,drop}, hyp@val@q50@margin. The paper's figures (92.98 / 94.8 / 90.9 / 92.8) are typed once as PAPER_CNN in the script and used as \RN{paper@cnn@...}. Std = sample std (n-1), same as the cnn_std row. Existing 309 keys unchanged.
- Validation preview stated as weak evidence: SVM Q50 drop exceeds the CNN 3-seed mean by +0.57 points, less than the CNN seed std (0.97); verdict left to Stage 8A.
- For Hana (10B.2, not edited): the validation CNN Q50 drop sentence uses the reference seed (rob@cnn@jpeg_q50@drop = 4.46); the pre-registered rule uses the 3-seed mean (robseed@mean@jpeg_q50@drop = 5.26). Platt scaling and GLCM are uncited; any new entry must be verified first.
- No stage notebook: no new src/ code in this stage (same as 10B.2).

## Notebooks
- notebooks/01_data … 06_robustness and full_project.ipynb contain all project code inline, generated from `src/`. `src/` is the reference: any code change is made in `src/` (tested by pytest) and the notebooks are regenerated, never edited by hand.
- notebooks/00_start.ipynb: the start cell only.

## Pin changes
- 2026-12-13: torch/torchvision pins written without the local build label (2.14.1, 0.29.1) so CPU and T4 runtimes both match; check_env compares public versions only.

## 10B.2 draft records
- Experiments section drafted with validation numbers right after Stage 6 (guide P1-8). No number is typed by hand: tools/report_numbers.py reads results/*.csv + stage5a_models.json and writes report/numbers.tex (macro \RN{key}) and report/numbers_list.md (key, value, source file). Re-run it whenever results/ changes.
- Open placeholders (red ??): CNN rows (Stage 5B / 6.6) and all test numbers (Stage 8A, filled at P3-7). Wording in [brackets] = interpretation for Hana to confirm. refs.bib is a draft; 10B.1 (Habiba) owns the final references.

## Handoff 1 records
- tools/check_handoff1.py checks every item of the guide's Handoff 1 checklist (files, pins, fingerprint, split hashes vs README, caches = train/val only, weights vs SHA256SUMS, Detector docstring, HYPOTHESIS committed before the first result, full pytest, val_results.csv reproduced from the saved models). docs/handoff1.md = instructions for Habiba.
- Hana's run (2026-12-13, fresh runtime): all checks passed. Habiba's run (2026-12-13, fresh Colab T4 runtime, commit dd36966): HANDOFF 1: 26/26 checks passed - READY for Habiba; 48 tests passed; seed fingerprint identical.

## Handoff 2 records
- tools/check_handoff2.py checks every item of the guide's Handoff 2 checklist: environment (pins, fingerprint, Drive, complete local unzip = 100,000 train files), 5B (paper_settings, cnn.py with CNNDetector, train.py, 3 seeds in cnn_models.json, reference = median seed, each .pt in Drive vs SHA256SUMS.txt and cnn_models.json, cnn_val.csv rows, 5B.5 verdict in the log), Stage 7 files (Grad-CAM images from val only), 6.6 (val_robustness.csv 3 models x 12 attacks, seed file 3 x 12, runner main() line, figures), 10B.1 (files, numbers.tex up to date with results/, no test_* result yet), the full pytest suite, and the guide's key check: baseline, SVM and reference CNN loaded through the runner's own loaders and scored with run_robustness on clean validation reproduce val_results.csv; the reference checkpoint (and seeds 1, 2) reproduce cnn_val.csv incl. the confusion matrix (CNN tolerance 0.0005 for a CPU/GPU difference; "identical" printed when exact).
- Habiba's run (2026-12-13, fresh Colab T4 runtime, commit 73d7e66 + these files): HANDOFF 2: 31/31 checks passed - READY for Hana; 70 tests passed; seed fingerprint identical.
- docs/handoff2.md: how Hana accepts, what exists, how to load the models for 8A, validation results, notes for 10B.2 and open items.

## P3-1 records (cross-review of Habiba's code, Hana)
- Review of commit 11f1abf: questions R1-R3 and answers in docs/p3-1_review_hana.md (answers copied here when given).
- Handoff 2 acceptance run by Hana (2026-12-16, fresh Colab runtime, commit 11f1abf, before the P3-1 changes): HANDOFF 2: 31/31 checks passed - READY for Hana; 70 tests passed; seed fingerprint identical; baseline, SVM, reference CNN and seeds 1-2 reproduced identically on validation.
- Fixed by Hana: Q10 load_images test guard + test (agreed in P2-1, never pushed); 10B.2 CNN Q50 sentence uses the 3-seed mean (pre-registered rule) and no longer calls 92.98% a test number; Haralick 1973 and Platt 2000 added to refs.bib (checked, sources in the file); Q2 FFT-window caveat in frequency_findings.md; notebooks regenerated.
- R1 decision (Hana, 2026-12-16): fix before 8A. GradCAM.maps now places each 13x13 cell at its receptive-field centre (pixel 2j + 3.5) instead of plain bilinear resizing (which stretched the map ~3 px outward per side); src/explain/geometry.py + tests/test_gradcam_geometry.py (4) + 1 test in test_gradcam.py -> 76 tests. Stage 7 re-run on validation (Hana, 2026-12-16, 76 tests passed): reference CNN acc 0.9394 unchanged; centre share (true class) REAL 0.256 (unchanged), FAKE 0.274 -> 0.304; correct FAKE 0.308, REAL->FAKE 0.276, FAKE->REAL 0.254; 13x13 statistics unchanged (peak REAL (0,0), FAKE (10,6); FAKE top row 0.088 vs middle 0.138). Conclusion strengthened: FAKE evidence is more central, not in the background. gradcam_stats.csv, both figures and numbers.tex (504) regenerated. R2 wording fixed in gradcam_findings.md.

## Stage 8A records — code freeze and the single test run (Hana leads, Habiba present)
- Code: src/eval/test_run.py (the only code that opens test images), src/eval/test_report.py (tables + figures from CSVs only), run_robustness(on_scores=...) in robustness.py, tests/test_test_run.py (7 tests -> 83), notebooks/08a_test_run.ipynb + full_project section (official cell behind RUN_OFFICIAL_TEST = False), docs/stage8a_viva_notes.md (incl. the invalidation checklist).
- Outputs: results/ test_results.csv, test_robustness.csv, test_predictions.csv.gz, tables.md, fig_*_test.png (4), test_run.json, TEST_SHA256SUMS.txt, TEST_RUN.lock; Drive results_8a/ gradcam_test.npz, test_explain.npz (+ copy of the hash list). Decision H1 applied: .npz stay in Drive, hashes in git.
- 8A.1 validation recorded before the freeze: val_results.csv (baseline 0.6725, SVM 0.8967, cnn_reference 0.9394), cnn_val.csv (3 seeds), val_robustness*.csv.
- Smoke test on validation (Hana, 2026-12-16, Colab T4, 6.7 min): 83 tests passed; all 6 smoke checks OK (baseline 0.6725, SVM 0.8967, cnn_reference 0.9394, seeds 0.9394/0.9397/0.9363 = recorded values); every attack row equal to val_robustness*.csv (e.g. SVM Q50 0.8384); validation hypothesis line reproduced (5.83 vs 5.26 ± 0.97).
- Freeze: commit bb0c2e8 (bb0c2e861111b28986a3f8e5d528a0ad46357229), clean working tree, pushed before the run.
- Official test run (Hana, 2026-12-16 16:32-16:46 UTC, Colab Tesla T4, 13.2 min): 5 models SHA-256 checked, test.idx sha e98e00e5a721 = README, 20,000 images (10,000/10,000); TEST_RUN.lock written; results pushed as 3614c4e. Drive results_8a/: gradcam_test.npz (1,337 images = 1,305 reference-CNN errors + 32 correct, 6.6 MB), test_explain.npz (8,211 images, 94.6 MB). Hashes of the 9 results/ files re-checked from GitHub: all OK.
- Results (results/tables.md): clean test accuracy baseline 67.42, SVM 89.42, CNN 93.47 ± 0.06 (seeds 93.47/93.53/93.41; reference seed 0 = 93.47); test - val within 0.5 points for every model (baseline +0.17, SVM -0.25, CNN mean -0.38). D9: +0.49 points vs the paper's 92.98 -> reproduced.
- Hypothesis (pre-registered rule): SVM clean->Q50 drop 5.66 vs CNN mean 5.06 ± 1.07 (seeds 4.03/6.16/4.98) -> SUPPORTED. Supplementary paired bootstrap (images only) margin 95% [+0.06, +1.13], 1.2% of resamples <= 0; but the margin (0.60) is below the CNN seed std and seed 1 (6.16) drops more than the SVM -> small effect, stated as such. Research question: the CNN is more accurate than the SVM at every JPEG quality (-3.9 to -4.7 points), so the SVM does NOT stay more accurate.
- Rounding note: Table 4 computes drops from the 4-decimal accuracies in test_robustness.csv; the exact values from test_predictions.csv.gz are SVM 5.67 (0.89425 - 0.83755), CNN 5.06 ± 1.06, margin +0.61 (= Table 3's acc_drop_vs_clean column). Same verdict. tables.md is kept as hashed; the report quotes the exact (Table 3) values.
- Other test findings: same failure pattern as validation - resize/blur push the SVM to chance (50.7-52.8%) and the CNN to 63-67% (blur 0.5: 77.3%); noise barely affects SVM/CNN but hurts the baseline (59.6% at sigma 5); JPEG >= Q75 changes nothing (files are already Q75). The CNN is the most accurate model under every condition.
- After 8A: tools/check_handoff2.py's "no test-set result exists yet" check fails by design (it was a pre-8A check).

## Stage 8B records — failure analysis (Hana; from the saved 8A files only)
- Code: src/analysis/failures.py, tests/test_failures.py (3 -> 86 tests), notebooks/08b_failures.ipynb + full_project section, docs/stage8b_viva_notes.md.
- Inputs: test_predictions.csv.gz, Drive results_8a/test_explain.npz + gradcam_test.npz (all hashes checked against TEST_SHA256SUMS.txt), train feature cache and the 20k training images as reference. No model run on test, no test feature computed.
- 8B.0 category names: fig_category_check.png (8 training REAL images per suffix) checked 2026-12-16 - every row shows its class (none = airplane, (2) automobile ... (10) truck) -> mapping confirmed.
- Incident: first run (b8f5fbb) crashed before writing results - train_reference passed root=None to dataset_base (tests always passed a root). Fixed (default DATA_ROOT), re-run 379869c.
- Run (Hana, 2026-12-16, Colab): 8A hashes verified; training reference HF q25 FAKE 0.677, q75 REAL 0.747; saturation 5-95% REAL 0.078-0.556, FAKE 0.019-0.723. Clean errors: baseline 6,516 (3,457 FAKE->REAL / 3,059 REAL->FAKE), SVM 2,115 (959/1,156), CNN 1,305 (813/492); 246 images fool all three.
- Groups (results/errors_findings.md): texture supported for SVM (53.0% / 48.5% vs 25%) and CNN (40.1% / 43.9%), at chance for the baseline; fools_all 5-6x above independence; category: bird and ship hardest, frog/deer easiest for SVM and CNN, baseline flat 28-37%; colour NOT supported (0.75-1.16x). Degraded: low-pass attacks -> almost only FAKE->REAL, JPEG Q50 -> mostly REAL->FAKE (both learned detectors read high-frequency energy).
- STAGE 8B COMPLETE.

## Bonus B4 records — JPEG-augmented training (Hana; VALIDATION ONLY, never the test set)
- Code: src/bonus/b4_jpeg_aug.py, tests/test_b4.py (8 -> 94 tests), notebooks/bonus_b4_jpeg_aug.ipynb + full_project section, docs/bonus_b4_viva_notes.md.
- Design: CNN = Stage 5B settings + per-epoch random JPEG quality 50-100 per image (src/attacks.jpeg; same init seed and shuffle order as Core seeds 0-2); SVM = Stage 5A 20k subsample, one random-quality copy per image (seed 4044), frozen C=100 gamma=0.01. Early stopping on CLEAN val loss. Decision rule fixed before the run (viva notes section 7).
- Outputs: Drive weights/bonus_b4/ (cnn_jpegaug_seed0-2.pt, svm_jpegaug.joblib, SHA256SUMS.txt); results/bonus_b4/ (b4_models.json, b4_cnn_history.csv, b4_val_robustness.csv, b4_summary.csv/.md, fig_b4_jpeg_curve.png). Core weights and 8A files untouched.
- Smoke (2,000/1,000, 2 epochs) OK. Real run (Hana, 2026-12-16, T4): B4 CNN seeds stopped at 12/11/12 epochs (best 7/6/7, ~35 s/epoch); B4 SVM features 51 s + fit 89 s; 8 detectors x 12 conditions on val ~36 s per condition. Sanity: 48 Core rows identical to the stored Stage 6 / 6.6 rows. Weight SHA-256 in Drive weights/bonus_b4/SHA256SUMS.txt and results/bonus_b4/b4_models.json. Pushed 5751a56.
- Result (results/bonus_b4/b4_findings.md): CNN Q50 88.58+/-0.93 -> 92.10+/-0.19, drop 5.26 -> 1.11 (clean cost 0.64); SVM Q50 83.84 -> 86.91, drop 5.83 -> 2.33 (clean cost 0.43). Verdict: improves for both models. Mechanism: Q50 false positives cut (CNN ~986 -> ~413, SVM 1,262 -> 811). Side effect: the B4 CNN is also better under resize/blur (+3.8 to +5.5, all seeds), the SVM unchanged. Test set never used.
- BONUS B4 COMPLETE.

## Bonus B3 records — cross-generator test (Hana; external data, CIFAKE test set NOT used)
- Code: src/bonus/b3_cross_generator.py, tests/test_b3.py (7 -> 101 tests), notebooks/bonus_b3_cross_generator.ipynb + full_project section, docs/bonus_b3_viva_notes.md.
- Data: Tiny-GenImage (HF TheKernel01/Tiny-GenImage, CC BY-NC-SA 4.0), validation part, revision 89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69. Discovery run (Hana, 2026-12-16): schema image{bytes,path}, label int, generator int; file 0 = 1,750 rows (875 real + 125 per generator except SD 1.4).
- First run (2026-12-16) stopped at the sample step: the validation part has real 3,500 and 500 per generator but SD 1.4 = 0. Fix: generators missing from validation are filled from the train part (file by file, only those rows); manifest lists them (from_train_part).
- Slice: 500 real + 250 per generator (8), seed 3; RGB -> centre crop -> 32x32 BOX -> JPEG Q75 4:2:0 (CIFAKE's format). Drive external/bonus_b3/tiny_genimage_b3_32px.npz, content hash in results/bonus_b3/b3_manifest.json. Frozen Core models only.
- Second run (Hana, 2026-12-16, CPU): SD 1.4 = 0 in validation AND in all 14 train files (6.6 GB scanned) -> SD 1.4 left out; SD 1.5 is the CIFAKE-family control. Slice 2,250 images (500 real + 7 x 250), content SHA-256 122206f6f16a... (b3_manifest.json). Original formats: real all JPEG, fakes all PNG (removed by the common Q75 step at 32x32; caveat in findings). File names confirm the generator mapping (ILSVRC2012_val_*, *_adm_*, *_biggan_*, GLIDE_*, *_midjourney_*, *_sdv5_*, VQDM_*, *_wukong_*).
- Result (results/bonus_b3/b3_findings.md): all images SVM 59.7 / CNN 50.3 +/- 1.4 (AUC ~0.56, chance). SD 1.5 and Wukong detected (SVM 92.4/88.0, CNN 82.4/83.5, AUC 0.76-0.82); ADM, BigGAN, GLIDE, Midjourney, VQDM AUC 0.42-0.52 for every model. Frequency trace generator-specific: top-band d SD 1.5 +0.34, Wukong +0.65 (CIFAKE +0.87); others -0.17 to -1.00.
- BONUS B3 COMPLETE.

## Bonus B5 records — hybrid CNN with an FFT channel (Hana; VALIDATION ONLY, never the test set)
- Code: src/bonus/b5_hybrid_fft.py, tests/test_b5.py (5 -> 106 tests), notebooks/bonus_b5_hybrid_fft.ipynb + full_project section, docs/bonus_b5_viva_notes.md.
- Design: CifakeCNN with a 4-channel first conv (+1,152 weights); channel 4 = log(1+|fftshift(fft2(BT.601 grey/255))|) (= Stage 3 log_spectrum, grey via OpenCV lookup table), standardised per position with TRAIN mean/std stored in the model. Training = Stage 5B settings, seeds 0-2, same shuffle order. Decision rule fixed before the run (viva notes section 4).
- Outputs: Drive weights/bonus_b5/ (hybrid_fft_seed0-2.pt, SHA256SUMS.txt); results/bonus_b5/ (b5_models.json, b5_cnn_history.csv, b5_val_robustness.csv, b5_summary.csv/.md, fig_b5_jpeg_curve.png).
- Smoke OK. Real run (Hana, 2026-12-16, T4): hybrid seeds stopped at 10/9/10 epochs (best 5/4/5, ~11 s/epoch); spectrum stats from train (DC mean 6.13); parameters 155,777 -> 156,929. Sanity: 36 Core rows identical to val_robustness_cnn_seeds.csv. Weight SHA-256 in Drive weights/bonus_b5/SHA256SUMS.txt and results/bonus_b5/b5_models.json.
- Result (results/bonus_b5/b5_findings.md): clean 93.85 +/- 0.19 -> 92.73 +/- 0.17 (worse, > seed std); Q50 drop 5.26 -> 5.23 (no change); resize/blur -7.5 to -10.8 points (AUC ~0.62 vs ~0.80). Hybrid overfits sooner. Verdict: this hybrid does not help.
- BONUS B5 COMPLETE. Bonus window (B4 -> B3 -> B5) closed.

## Stage 9 records — Gradio demo with B1 JPEG slider (Hana)
- Code: app.py (launcher), src/demo/app.py, tests/test_demo.py (13 -> 119 tests), notebooks/09_demo.ipynb + full_project section, README "Run the demo", docs/stage9_viva_notes.md.
- Design: any upload -> EXIF rotation, alpha on white, grayscale/16-bit/palette -> RGB, centre crop, BOX resize to 32x32. Core models: baseline, SVM, CNN reference seed 0 (SHA-256 checked); threshold 0.5. Spectrum = Stage 3 log_spectrum; Grad-CAM = Stage 7 class (CNN only). B1: JPEG via src.attacks.jpeg (the Stage 6 attack), quality 30-100, plus a per-image quality sweep chart. Final results tab built from test_results.csv / test_robustness.csv (tests check it equals tables.md Tables 1-2) + fig_jpeg_curve_test.png + 3 Stage 8B error figures. B4 CNN only in its own tab "Bonus B4 — validation-only experiment". Examples = 6 validation images (never test).
- Run (Hana, 2026-12-20, Colab): 119 tests passed; `python app.py` launched, gradio.live link opened. Pipeline check: 200 random validation images through the demo's upload path -> baseline 62.5%, SVM 92.0%, CNN 96.5% (expected levels; 200 images only).
- 9.3 slider (gallery examples, validation): fake "dog" Q100 SVM 88.2% / CNN 84.1% P(AI) -> Q40 about 6% / about 45% (both flip to Real; read from the sweep chart); fake "deer" Q100 98.9% / 100% -> stays AI-generated down to Q30 (SVM dips to about 88% at Q40); real "airplane" stays Real at every quality (P(AI) <= about 6%). Single-image observations, not results; Q40/Q30 are harsher than the tested range (Q50).
- 9.6: Final results tab matches results/tables.md Tables 1-2 cell for cell (checked on screen; also test_final_results_match_tables_md). B4 tab shows the validation curve.
- Outside images (photos not from CIFAKE) are often misclassified: expected domain-shift limit, the same one Bonus B3 measured; demo caveat line says so.
- After the run: gallery label changed to "first 3 = REAL, last 3 = AI-generated".
- STAGE 9 COMPLETE.

## Stage 10A records — clean-clone reproduction (Hana)
- Code: reproduce.sh, src/reproduce.py, tests/test_reproduce.py (15 -> 134 tests), notebooks/reproduce.ipynb + full_project section, docs/stage10a_viva_notes.md. README rewritten (10A.3: purpose, results, layout, Colab run, reproduction, demo, split hashes, citation, licences, AI-assistance note). .gitignore: .gradio/. Stage 9 backup screenshots: docs/demo_screenshots/ (5 PNG from Hana's demo run).
- Design: git clone of HEAD into an empty folder (/content/repro_10a); committed results/ copied aside as the reference, then deleted in the clone (kept: 8A outputs, hand-written findings, B3 slice description); idx files deleted; new empty weights/ and cache/; every stage re-run in its own process (1, 2, 3, 4, 5A, 5B, 6 + 6.6, 7, 8B, B4, B3, B5, report numbers); 8A outputs SHA-256-checked and tables.md + 4 test figures rebuilt from them in rebuild_8a/; per-file comparison (EXACT / CLOSE within 0.002 + 0.2% / DIFFERENT / MISSING) -> results/reproduction_10a.md. Never calls the 8A test script; never writes to Drive weights/ or results_8a/.
- Local checks before Colab (Claude, no real data): 15 tests pass; mock run with 120,000 random JPEGs under the real CIFAKE file names -> Stage 2 regenerated the frozen split hashes exactly (449802414daf / b378a37add35 / e98e00e5a721); clone, wipe, resume, compare and report work. tables.md rebuilt from the committed 8A files has exactly the 8A SHA-256; the 4 test figures redraw with different pixels on this machine (different fonts), so they are reported, not judged.
- Colab run (Hana, date, T4): (fill in) verdict line, status counts, CLOSE files, minutes per step.
- STAGE 10A: (fill in)

## Incidents
- 2026-12-13 (Habiba): the local copy /content/data/cifake was an incomplete unzip (70,513 of 120,000 files; train/REAL/0051 (3).jpg 0 bytes). The start cell only checks that the folder exists, and Handoff 1 opens only val images, so it was found by the Stage 5B smoke run (PIL UnidentifiedImageError). Fixed by deleting the folder and re-unzipping: 120,000 files, all 100,000 train/val images readable, cifake.zip SHA-256 = Stage 1 value. Suggestion for Hana (her file): make the start cell check the file count (120,000) instead of the folder.
- 2026-12-13: commit 3a86cfa ("Created using Colab", via File > Save a copy in GitHub) overwrote notebooks/full_project.ipynb with an older version without Stage 5A. Fixed by merging with our version kept (-s ours). Rule: generated notebooks change only through regenerated files + push, never via "Save a copy in GitHub".

## Open items before Handoff 1
- Licence text from the Kaggle page (Stage 1.1).
- Habiba: Setup steps 5-6 (run 00_start, same seed fingerprint) - DONE 2026-12-13 (P2-1).
