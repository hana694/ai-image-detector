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

Full test suite: 48 tests (8 data + 8 split + 12 features + 2 analysis + 9 models + 9 robustness), all passing on 2026-12-13.

## Setup records
- requirements.txt generated once on a fresh Colab runtime by tools/pin_requirements.py; every package pinned with `==` (numpy 2.4.6, opencv-python 5.1.0.95, scipy 1.16.3, scikit-image 0.25.2, scikit-learn 1.6.1, torch 2.14.1, torchvision 0.29.1, matplotlib 3.10.0, pandas 2.2.3, gradio 6.33.0, pillow 13.0.0, kaggle 2.0.2, pytest 9.2.0).
- Smoke test (Setup step 6): seed fingerprint `python=0.6394267985 numpy=0.3745401188 torch=0.8822692633`; 8 tests passed at that point. Habiba must reproduce the same fingerprint (pending).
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
- Hana's run (2026-12-13, fresh runtime): all checks passed. Habiba's run: (fill in)

## Incidents
- 2026-12-13: commit 3a86cfa ("Created using Colab", via File > Save a copy in GitHub) overwrote notebooks/full_project.ipynb with an older version without Stage 5A. Fixed by merging with our version kept (-s ours). Rule: generated notebooks change only through regenerated files + push, never via "Save a copy in GitHub".

## Open items before Handoff 1
- Licence text from the Kaggle page (Stage 1.1).
- Habiba: Setup steps 5-6 (run 00_start, same seed fingerprint).
