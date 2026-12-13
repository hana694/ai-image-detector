# Implementation log

Who wrote each component, the test that proves it, and every decision or deviation.
AI-assistant use is declared here (D24): code drafted with Claude, reviewed and run by the owner.

| Date | Stage | Component | Author | Test / evidence | Notes |
|---|---|---|---|---|---|
| 2026-12-13 | Setup | .gitignore, src/seeds.py, src/check_env.py, tools/pin_requirements.py, notebooks/00_start.ipynb, requirements.txt | Hana (Claude-assisted) | check_env: 13/13 pins match; seed fingerprint python=0.6394267985 numpy=0.3745401188 torch=0.8822692633; 8 tests passed | torch/torchvision pinned without +cpu/+cuXX build label so CPU and T4 runtimes both match |
| 2026-12-13 | 1 | src/data.py, src/data_stats.py, src/format_check.py, notebooks/01_data.ipynb | Hana (Claude-assisted) | tests/test_data.py (8 passed); outputs below | Kaggle auth via KAGGLE_API_TOKEN (KGAT_ token) in Colab Secrets |

## Stage 1 records (2026-12-13, Colab CPU runtime)
- **1.1 Dataset zip:** `data/cifake.zip` in the shared Drive folder, 109.6 MB, SHA-256 `1839206c1462371f5c885eda1660b448ea7abf52ee81fcc71e5e4651a4a11389`. Kaggle dataset `birdy654/cifake-real-and-ai-generated-synthetic-images` (Kaggle CLI 2.0.2). Licence: Kaggle lists "other"; licence text from the dataset page: TODO.
- **1.1b Folder tree:** `cifake/{train,test}/{REAL,FAKE}`, no wrapper folder, all files `.jpg`.
- **1.2 Counts:** train REAL 50,000 / FAKE 50,000; test REAL 10,000 / FAKE 10,000 (results/data_stats.csv). Test files counted from names only, never opened.
- **1.4 Sample grid:** results/fig_samples.png (train only, seed 42). Visual note: fakes show smoother/blurred backgrounds, centred subjects, stronger colour; reals are noisier and more cluttered -> expect less high-frequency energy in fakes (check in Stage 4).
- **1.5 File-format finding (100 REAL + 100 FAKE train files, seed 42):** both classes JPEG, 32x32, RGB, estimated quality 75 with an exact IJG table match for all 200 files, 4:2:0 chroma subsampling; mean size 924 B (REAL) vs 933 B (FAKE). VERDICT: both classes share one format/quality/subsampling -> no compression shortcut between classes. Consequence for Stage 6: the clean images are already JPEG Q75, so re-compression at Q95/Q90 is expected to change little; Q50 is the first level harsher than the original compression. State this in the report.

## Pin changes
- 2026-12-13: torch/torchvision pins written without the local build label (2.14.1, 0.29.1); check_env compares public versions only.

## Actual hours
| Stage | Planned | Actual |
|---|---|---|
| Setup | 1.5 h | |
| 1 | 1.5 h | |

## Stage 3 records (2026-12-13, Colab CPU)
- Code: src/preprocess.py, src/features/{fft,residual,texture,build}.py, tests/test_features.py (28 tests pass in total). Author: Hana (Claude-assisted).
- Decisions: grayscale BT.601 on RGB, /255 (D2); FFT radial profile = 16 full rings (corner frequencies r>=16 excluded); residual = gray - 3x3 median (reflect border), kurtosis=0 if variance=0; GLCM quantised to 32 levels, distance 1, 4 angles averaged.
- Caches in Drive cache/features/: train (90000, 23) and val (10000, 23), with idx SHA-256 in *_meta.json. No test cache. Build time 372 s + 42 s.
- First look (train means, not a result): FAKE has higher high-frequency energy (fft_r15 0.72 vs 0.58), residual variance (0.0033 vs 0.0022) and GLCM contrast (17.2 vs 12.5) than REAL. Opposite of our visual guess; to explain in Stage 4.
