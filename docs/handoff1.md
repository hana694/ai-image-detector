# Handoff 1 — Hana → Habiba (end of Phase 1)

## How to accept the handoff (Habiba, fresh Colab runtime)
1. Hana has shared the Drive folder `ai-image-detector-shared` with you (Editor) and added you to the GitHub repo `hana694/ai-image-detector`.
   In "Shared with me", right-click the folder → *Organise → Add shortcut* → *My Drive*, so it appears at `/content/drive/MyDrive/ai-image-detector-shared`.
2. Add your own Colab secrets: `GITHUB_TOKEN` (your token, repo access). `KAGGLE_API_TOKEN` is not needed: the dataset zip is already in Drive.
3. Run the start cell of `notebooks/00_start.ipynb` (it also sets your git name from your token, so commits work), then its last cell:
   ```
   !python tools/check_handoff1.py
   ```
   It checks every item of the guide's Handoff 1 checklist, runs all tests and re-scores the saved models on validation.
   Expected last line: `HANDOFF 1: N/N checks passed - READY for Habiba`. Your seed fingerprint must equal Hana's
   (`python=0.6394267985 numpy=0.3745401188 torch=0.8822692633`); the script checks it.

## What exists (Phase 1)
| Stage | Code | Results / data |
|---|---|---|
| Setup | `src/seeds.py`, `src/check_env.py`, `requirements.txt` (all `==`) | — |
| 1 Data | `src/data.py`, `src/data_stats.py`, `src/format_check.py` | Drive `data/cifake.zip`; `results/data_stats.csv`, `fig_samples.png` |
| 2 Splits | `src/split.py` | `data/splits/*.idx` (hashes in README), `HYPOTHESIS.md` |
| 3 Features | `src/preprocess.py`, `src/features/*` | Drive `cache/features/` (train, val only) |
| 4 Frequency | `src/analysis/frequency.py` | 6 figures, `frequency_stats.csv`, `frequency_findings.md` |
| 5A Models | `src/eval/metrics.py`, `src/models/*` | Drive `weights/*.joblib` + `SHA256SUMS.txt`; `val_results.csv`, `svm_grid.csv`, `feature_ablation.csv` |
| 6 Robustness | `src/attacks.py`, `src/eval/robustness.py` | `val_robustness.csv`, `fig_jpeg_curve.png`, `fig_robustness_*.png` |
| 10B.2 draft | `report/sec_experiments.tex`, `tools/report_numbers.py` | `report/numbers.tex` (generated) |

Per-stage explanations: `docs/stage1..6_viva_notes.md`. All decisions and numbers: `IMPLEMENTATION_LOG.md`.
Notebooks `01..06` and `full_project.ipynb` contain all code inline; they are generated from `src/` — change code in `src/`, never edit the notebooks by hand, and never use Colab's "Save a copy in GitHub" on them.

## Rules that are fixed (please keep)
- Labels 0 = REAL, 1 = FAKE; positive class = FAKE in every metric. One metrics function: `src/eval/metrics.compute_metrics`.
- Test set: never opened before Stage 8A (`src/data.py` raises `PermissionError`; `build_cache` refuses `test`; the robustness runner refuses `split="test"`).
- `results/val_results.csv` and `val_robustness.csv` are merged by key, so your CNN rows are added next to ours with `write_rows(...)`.

## The Detector interface (what you need for 6.6)
```python
class CNNDetector:
    name = "cnn_reference"            # this exact name gets the CNN colour/marker in the figures and the \RN{...@cnn@...} report keys
    def predict_proba(self, images):  # uint8 (N, 32, 32, 3) raw RGB -> np.ndarray P(fake), shape (N,), values in [0, 1]
        ...                           # normalise exactly as in training, run the network in eval mode, return softmax/sigmoid P(fake)
```
Then in `src/eval/robustness.py` → `main()`: `detectors = list(load_detectors(weights_dir)) + [CNNDetector(...)]`, run
`python -m src.eval.robustness`, check that both sanity lines say OK, and re-run `python tools/report_numbers.py`.
Add the CNN's clean validation row to `results/val_results.csv` with `write_rows` (model name `cnn_reference`, split `val`).

## Results to know before you start
- SVM (23 DIP features): val accuracy 89.67%, AUC 0.958; pixel baseline 67.25%. Paper's CNN: 92.98% (test).
- SVM robustness: unchanged for JPEG quality ≥ 75 (images are already Q75), −5.83 points at Q50 (the hypothesis number your CNN is compared against), chance level under resize and blur σ=1.

## Open items (not blocking)
- Licence text of the Kaggle dataset page (Stage 1.1).
- Your seed fingerprint check (done by `check_handoff1.py`).
