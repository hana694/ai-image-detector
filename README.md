# ai-image-detector

**Real vs AI-generated image detection on CIFAKE** — DIP course project (Hana, Habiba).

We reproduce the CNN of Bird & Lotfi (IEEE Access 2024) on the CIFAKE dataset (32 × 32 real CIFAR-10 photos vs
Stable Diffusion 1.4 images) and extend it with classical digital-image-processing features (Fourier spectrum rings,
noise residual statistics, GLCM texture) in an SVM, a pre-registered JPEG-robustness hypothesis, Grad-CAM explanations,
a failure analysis, three bonus experiments and a live demo.

Label convention: 0 = REAL, 1 = FAKE. Positive class = FAKE.

## Results (official test set, n = 20,000, evaluated once in Stage 8A)

Accuracy in %. Copied from [`results/tables.md`](results/tables.md), which is generated from `results/test_results.csv`
and `results/test_robustness.csv`; all 12 degradations, the hypothesis test and the per-quality comparison are there.

| Model | Clean accuracy | ROC-AUC | Accuracy at JPEG Q50 | Accuracy after resize ×0.5 |
|---|---|---|---|---|
| Baseline (logistic regression on pixels) | 67.42 | 73.42 | 65.43 | 62.51 |
| SVM (RBF) on 23 DIP features | 89.42 | 95.82 | 83.76 | 50.66 |
| CNN (Bird & Lotfi, reproduced), mean ± std of 3 seeds | 93.47 ± 0.06 | 98.29 ± 0.08 | 88.41 ± 1.04 | 63.13 ± 1.80 |

- **Reproduction:** CNN 93.47 ± 0.06% vs the paper's 92.98% (+0.49 points, within the ±3-point criterion).
- **Pre-registered hypothesis** ([`HYPOTHESIS.md`](HYPOTHESIS.md)): the SVM loses more accuracy under JPEG Q50 than the CNN
  -> supported on the test set, by a small margin (Table 4 in `results/tables.md`).
- **Bonus experiments** (validation or external data only, never the test set): B4 JPEG-augmented training
  ([`results/bonus_b4/`](results/bonus_b4/)), B3 cross-generator test ([`results/bonus_b3/`](results/bonus_b3/)),
  B5 hybrid CNN with an FFT channel ([`results/bonus_b5/`](results/bonus_b5/)).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | all code, one module per stage (`data`, `split`, `features/`, `analysis/`, `models/`, `train.py`, `attacks.py`, `eval/`, `explain/`, `bonus/`, `demo/`, `reproduce.py`) |
| `tests/` | pytest suite (`python -m pytest tests -q`) |
| `notebooks/` | `00_start` + one notebook per stage with all code inline, `full_project.ipynb` (everything), `reproduce.ipynb` |
| `results/` | every table, CSV and figure; Stage 8A test outputs with `TEST_SHA256SUMS.txt` and `TEST_RUN.lock` |
| `data/splits/` | the frozen train / val / test index files (hashes below) |
| `docs/` | per-stage viva notes, handoff and review records |
| `report/` | the final report: `report.tex` + one `sec_*.tex` per section; `numbers.tex` is generated from `results/` by `tools/report_numbers.py` (`numbers_list.md` names each number's source) |
| `app.py` | the demo launcher (Stage 9) |
| `reproduce.sh` | clean-clone reproduction of everything (Stage 10A) |
| `IMPLEMENTATION_LOG.md` | what was run, when, on which hardware, with which result |

## How to run (Google Colab)

Data and weights live in the shared Drive folder `ai-image-detector-shared/` (`data/cifake.zip`, `cache/`, `weights/`,
`results_8a/`, `external/`), never in git.

1. **Colab Secrets** (key icon): `GITHUB_TOKEN` (a token with access to this repository), Notebook access on.
   `KAGGLE_API_TOKEN` is only needed to download CIFAKE again (Stage 1 or `reproduce.sh --kaggle`).
2. **Drive:** `ai-image-detector-shared` must be in *My Drive* (for a shared folder: *Organise → Add shortcut*).
3. **Start cell:** run the first cell of `notebooks/00_start.ipynb`. It mounts Drive, clones/pulls the repository,
   installs the pinned `requirements.txt`, checks the versions and unzips CIFAKE to `/content/data/cifake`.
4. **Run order:** `01_data` → `02_splits` → `03_features` → `04_frequency` → `05_models` (5A) → `05b_cnn` →
   `06_robustness` → `07_gradcam` → `08a_test_run` (done once; locked) → `08b_failures` → `bonus_b4` → `bonus_b3` →
   `bonus_b5` → `09_demo`. CPU is enough except 5B, B4 and B5 (T4 GPU).

**Test-set rule.** The CIFAKE test images were evaluated exactly once, in Stage 8A (`results/TEST_RUN.lock`).
Every later stage reads the saved 8A files; nothing evaluates the test set again.

## Reproduce everything (Stage 10A)

On a **T4 GPU** runtime, after the start cell:

```
%cd /content/ai-image-detector
!bash reproduce.sh
```

`reproduce.sh` makes a clean clone of the committed code into an empty folder (`/content/repro_10a`), deletes its
results, retrains and re-evaluates every stage on train/validation (1, 2, 3, 4, 5A, 5B, 6, 6.6, 7, 8B and the bonuses),
checks the Stage 8A test outputs against `results/TEST_SHA256SUMS.txt`, rebuilds the 8A tables and figures from the
saved files, regenerates `report/numbers.tex`, and compares every file with the committed one. The verdict and a
per-file table are written to [`results/reproduction_10a.md`](results/reproduction_10a.md). About 2 hours;
`--core-only` skips the bonuses. It never runs the 8A test script. `notebooks/reproduce.ipynb` does the same.

**Our result (T4, Dec 2026):** strict verdict NOT REPRODUCED. The data, splits, features, frequency analysis and final
SVM reproduce exactly, and the 8A test files pass their hash check. The GPU-trained CNN is not bit-reproducible
(93.81 ± 0.31 vs 93.85 ± 0.19 on validation), so every CNN-derived number moves within seed-to-seed variation.
Every conclusion holds under the decision rules fixed in advance. Details are in
[`results/reproduction_10a_findings.md`](results/reproduction_10a_findings.md). If you only want to redo the
comparison: `python -m src.reproduce --compare-only [--rerun <steps>]`.

## Run the demo (Stage 9)

Deliverable: `app.py` (launcher) + `src/demo/app.py` (the app) + this launch procedure. A **CPU runtime is enough**.

1. New Colab notebook → *Runtime → Change runtime type → CPU*. Open `notebooks/00_start.ipynb` and run its first cell
   (mounts Drive, clones the repo, installs the pinned libraries, unzips CIFAKE for the example gallery).
2. Run in a new cell:
   ```
   %cd /content/ai-image-detector
   !python app.py
   ```
   The output prints `models loaded and SHA-256 checked: ...` and then a public `https://....gradio.live` link.
   Open it (any browser, phone included). The cell keeps running while the demo is up; stop it with the Stop button.
   `notebooks/09_demo.ipynb` does the same with all code inline.
3. The public link **expires after 72 hours**: relaunch about one hour before the presentation and share the new link.

What the demo shows: Real / AI-generated from the three frozen Core models (baseline, SVM, CNN reference seed) with
confidence; the image as the models see it (**32 × 32**, the models' input size); its Fourier spectrum; the CNN's Grad-CAM;
the B1 JPEG-quality slider (100 → 30, live); a *Final results* tab read from the official Stage 8A files; and a separate
*Bonus B4 — validation-only experiment* tab. Weights come from Drive `ai-image-detector-shared/weights/` and are refused if
their SHA-256 differs from `results/stage5a_models.json`, `results/cnn_models.json` or `results/bonus_b4/b4_models.json`.
Options: `python app.py --no-share` (local link only), `--no-b4` (skip the bonus model).

## Submission checklist (Stage 12.4)

Ticked by Hana and Habiba before submission. `python tools/check_submission.py` checks every item a program can check.

**Course pipeline stages**

| | Course pipeline stage | Where we meet it |
|---|---|---|
| [x] | 1. Problem + one comparative research question | [`HYPOTHESIS.md`](HYPOTHESIS.md) (pre-registered, Stage 2); report: Introduction, Results (answer to the research question) |
| [x] | 2. Data, split before tuning | Stages 1–2: `src/data.py`, `src/split.py`, `data/splits/` (hashes below); report: Problem and Data |
| [x] | 3. Preprocessing, each step justified | Stage 3: `src/preprocess.py`, `src/features/`; report: Methodology |
| [x] | 4. Core method, Type D (detect, attack, trade-off) | Stages 3–6: features, SVM, CNN, `src/attacks.py`, `src/eval/robustness.py`; report: Methodology, Experiments, Results |
| [x] | 5. Baseline + classical + learned, same data, same metrics | Stages 5A, 5B: `src/models/`, `src/train.py`; `results/val_results.csv`, `results/test_results.csv` |
| [x] | 6. Evaluation beyond one score | Stage 6 robustness curves (`results/fig_*_test.png`) + Stage 4 frequency figures; report: Experiments, Results |
| [x] | 7. Failure-case analysis | Stage 8B: `src/analysis/failures.py`, `results/errors_findings.md`; report: Failure Analysis |
| [x] | 8. Intermediate stages + UI | Stage 4 spectra, Stage 7 Grad-CAM (`results/fig_gradcam*.png`), Stage 9 demo (`app.py`) |
| [x] | 9. Documentation, report, reproducible code | Stages 10A–10C: `reproduce.sh`, `results/reproduction_10a.md`, `report/`, `docs/`, `IMPLEMENTATION_LOG.md` |

**The four required deliverables (D29)**

| | Deliverable | Where |
|---|---|---|
| [x] | Complete project code | this repository (`src/`, `tools/`, `tests/`, `notebooks/`); final commit recorded in `docs/stage12_viva_notes.md` |
| [x] | Final project report | `report/report.pdf`, built from `report/report.tex` |
| [x] | Working project demo | `app.py` + "Run the demo" above; shown live in the presentation (slide 11) |
| [x] | The research paper we reproduced | Bird & Lotfi, *IEEE Access* 12 (2024), [doi:10.1109/ACCESS.2024.3356122](https://doi.org/10.1109/ACCESS.2024.3356122), [arXiv:2303.14126](https://arxiv.org/abs/2303.14126) |

**Presentation and submission**

| | Item | Record |
|---|---|---|
| [x] | Slides | `slides/CIFAKE_slides.pptx` (11 slides, speaker notes with timings) |
| [ ] | 12.1 Two timed run-throughs, demo from a fresh Colab CPU runtime | `docs/stage12_viva_notes.md` §2 |
| [ ] | 12.2 / 12.3 Viva drills (3 own-code + 2 other's-code questions each) | `docs/stage12_viva_notes.md` §3, questions in `docs/viva_question_bank.md` |
| [ ] | 12.5 Submitted through the course channel | `docs/stage12_viva_notes.md` §4 |
| [ ] | Signed off by Hana | |
| [ ] | Signed off by Habiba | |

## Split hashes

Created by `python -m src.split` (seed 42, 10% validation, stratified).
Verify with `sha256sum data/splits/*.idx`.

| File | Images | SHA-256 |
|---|---|---|
| data/splits/train.idx | 90000 | `449802414daffea72fef33ef4c4f59fd759dccd7ad3ebde6b1ca97b7c05e11ed` |
| data/splits/val.idx | 10000 | `b378a37add35e24513c7a266a3dd5f55f214ca6ae55c6a253e3c9adf8345f4be` |
| data/splits/test.idx | 20000 | `e98e00e5a7219bd7a92efcdaede16ee71b292198d381dcaea2e6db19e935d87c` |

## Citation, data and licences

- Paper reproduced: J. J. Bird and A. Lotfi, "CIFAKE: Image Classification and Explainable Identification of
  AI-Generated Synthetic Images," *IEEE Access*, vol. 12, pp. 15642–15650, 2024, doi:10.1109/ACCESS.2024.3356122.
- Dataset: CIFAKE, Kaggle `birdy654/cifake-real-and-ai-generated-synthetic-images` (zip SHA-256 `1839206c1462…`,
  Stage 1). Real images come from CIFAR-10 (Krizhevsky, 2009). See the Kaggle page for the dataset's licence.
- Bonus B3 data: Tiny-GenImage (`TheKernel01/Tiny-GenImage`, pinned revision in `results/bonus_b3/b3_manifest.json`),
  CC BY-NC-SA 4.0; the images are kept in Drive only, never in git.
- AI assistance: code, documents and reviews were prepared with the help of an AI assistant (Claude); every result was
  produced by our own runs, recorded in `IMPLEMENTATION_LOG.md`.
