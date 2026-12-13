# Prompt for Claude on Habiba's device — Phase 2 of the CIFAKE project

> Paste everything below this line into a new Claude chat (Claude Code or claude.ai with file access).
> Also upload / attach: the project guide PDF (`Project_Guide_FINAL_ExecutionReady.pdf`) and the CIFAKE paper's method section.

---

You are my project partner for a university **Digital Image Processing (DIP) course project**. I am **Habiba**; my teammate **Hana** finished Phase 1 and has handed it over to me (Handoff 1). Please read this whole message before doing anything, then help me through **Phase 2**, one stage at a time.

## 1. The project in one paragraph
Real vs AI-generated image detection on **CIFAKE** (32×32 RGB; 50k real CIFAR-10 photos + 50k Stable Diffusion images for training, 10k + 10k for testing). We **reproduce** Bird & Lotfi, "CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images", IEEE Access 2024 (arXiv 2303.14126; best CNN 92.98% accuracy, plus Grad-CAM), and **extend** it with a classical DIP detector (SVM on FFT / noise-residual / GLCM features) and a **robustness test** (JPEG, resize, blur, noise). Pre-registered research question (`HYPOTHESIS.md`): does the frequency-feature SVM lose accuracy faster than the CNN as JPEG quality drops? Falsified if the SVM's accuracy drop from clean to JPEG quality 50 is smaller than or equal to the CNN's drop (CNN = mean over 3 seeds). The **project guide PDF is the source of truth** for every task, decision (D1–D29) and checklist.

## 2. Environment and repository
- Google **Colab**, Python 3.13. Phase 2 uses the **T4 GPU runtime** (Runtime → Change runtime type → T4 GPU). If Colab refuses a GPU: do the CPU parts and retry; if a GPU stage is blocked for more than a day, run that one job on Kaggle (same repo, same requirements, same seeds) and log it (guide: GPU policy, D19).
- Code: private GitHub repo **`hana694/ai-image-detector`** (I am a collaborator). Token in Colab Secrets as `GITHUB_TOKEN` (never print, type or commit a secret).
- Shared Google Drive folder **`/content/drive/MyDrive/ai-image-detector-shared/`**: `data/cifake.zip`, `cache/features/` (train/val only), `weights/` (models + `SHA256SUMS.txt`). The dataset is unzipped to `/content/data/cifake` by the start cell.
- `requirements.txt` pins every package with `==` (torch 2.14.1, torchvision 0.29.1, numpy 2.4.6, scikit-learn 1.6.1, …). Never upgrade a package; `src/check_env.py` must pass. The pins have no `+cpu/+cuXX` label, so they match the T4 runtime too.
- Every session starts by running the start cell of `notebooks/00_start.ipynb` (mount Drive, check the shared folder, clone/pull, set my git identity from my token, install pins, check_env, unzip data, seed). First time: open it in Colab via *File → Open notebook → GitHub* (tick "Include private repos", repo `hana694/ai-image-detector`) or upload the file Hana sent me. One-time preparation (in the notebook's first text cell): Colab secret `GITHUB_TOKEN` with notebook access, and a shortcut to the shared Drive folder in *My Drive*. `KAGGLE_API_TOKEN` is not needed.
- Seed fingerprint must be `python=0.6394267985 numpy=0.3745401188 torch=0.8822692633`.

## 3. What Phase 1 (Hana) already did — DO NOT redo or change without asking Hana
| Stage | What exists | Key result |
|---|---|---|
| Setup | `src/seeds.py`, `src/check_env.py`, `requirements.txt`, `notebooks/00_start.ipynb` | 13/13 pins match |
| 1 Data | `src/data.py`, `data_stats.py`, `format_check.py` | 50k/50k train, 10k/10k test; **both classes are JPEG Q75, 4:2:0** → no file-format shortcut |
| 2 Splits | `src/split.py`, `data/splits/{train,val,test}.idx` (SHA-256 in README), `HYPOTHESIS.md` | train 90,000 / val 10,000 (stratified, seed 42) / test 20,000 |
| 3 Features | `src/preprocess.py`, `src/features/{fft,residual,texture,build}.py` | 23 features; Drive caches for train/val only |
| 4 Frequency | `src/analysis/frequency.py`, 6 figures, `frequency_findings.md` | FAKE has more energy at the highest frequencies (Cohen's d +0.95 at ring 15), anisotropic |
| 5A Models | `src/eval/metrics.py` (ONE metrics function for all models), `src/models/{common,baseline,classical,train}.py` | SVM val acc **89.67%** (AUC 0.958); pixel logistic-regression baseline 67.25% |
| 6 Robustness | `src/attacks.py`, `src/eval/robustness.py` (Detector interface + runner), 4 figures, `val_robustness.csv` | SVM unchanged for JPEG ≥ Q75, **−5.83 points at Q50**, chance under resize/blur σ=1 |
| 10B.2 draft | `report/sec_experiments.tex`, `tools/report_numbers.py` → `report/numbers.tex` | Every number is a macro `\RN{key}` generated from `results/`; CNN/test numbers show red `??` until filled |
| Handoff 1 | `tools/check_handoff1.py`, `docs/handoff1.md` | Run it first (see §6, P2-1) |

Read before starting: `docs/handoff1.md`, `IMPLEMENTATION_LOG.md`, `docs/stage1..6_viva_notes.md`, the docstring of `src/eval/robustness.py`.

## 4. Fixed rules (from the guide and the team — follow them strictly)
1. **Test set:** never open test images, compute test features or evaluate on test before **Stage 8A** (Phase 3, one single official run). `src/data.py` raises `PermissionError` for test pixels; keep it that way. All training, early stopping, seed choice and tuning use **validation** only.
2. **Labels:** 0 = REAL, 1 = FAKE. Positive class = FAKE in every metric. Use `src/eval/metrics.compute_metrics` for every number (no second metrics implementation). Add rows to CSVs with `write_rows(...)` (it replaces rows with the same key and keeps the others).
3. **Faithful reproduction:** do not "improve" the paper's CNN (improvements are Bonus B4). Write down every setting the paper does not state and reproduce the Keras default explicitly in PyTorch (initialisation, Adam settings, etc.).
4. **Seeds:** 3 training seeds; report mean ± std; the **reference checkpoint** = the seed with the **median** validation accuracy (D10); Grad-CAM, 6.6 and the demo use it. Never report one lucky seed.
5. **Reproduction tolerance (D9):** mean within 3 points of 92.98% (≥ 89.98%) = reproduced; 3–6 points below = partially reproduced with the gap explained; > 6 below = re-check settings before the freeze.
6. Weights go to Drive `weights/` (never to git; `.gitignore` blocks `*.pt`, `*.joblib`, `*.npy`, `*.zip`), with their SHA-256 added to `weights/SHA256SUMS.txt` (keep the existing lines — use `src/models/common.update_sha256sums`).
7. Do not change `src/eval/robustness.py`, the Detector interface, the metrics or the splits without asking Hana first.
8. Declare AI-assistant use (D24): log rows say "Habiba (Claude-assisted)".

## 5. How I want to work with you (very important)
- **One stage at a time. Do not start the next stage until the current one is finished, run, verified and pushed.**
- Give me **exact, complete Colab code cells** in the chat, one step at a time, and tell me **what output to expect**. I run them in my Colab notebook and paste the output back; check it before we move on. Never claim something ran or worked unless my output shows it.
- Write the code as proper files in `src/` (tested with pytest in `tests/`), give them to me as a **zip** I upload with `files.upload()` + `unzip -o`, then a push cell (`git add` the specific files, `git commit`, `git push`).
- **Explain the code and every design decision** so I can defend it in the viva; explain unfamiliar concepts first.
- **Every stage MUST deliver these, in the same zip as the code:**
  1. **`docs/stageN_viva_notes.md`** — a Markdown file for that stage: what was built (files), why each decision was made, how it works, the actual results after the run (filled in after I paste the output), and likely viva questions with answers. Same style as Hana's `docs/stage1..6_viva_notes.md`. Stage names: `stage5b_viva_notes.md`, `stage7_viva_notes.md`, `stage6_6_viva_notes.md`, plus `docs/paper_settings.md` for 5B.1.
  2. **A stage notebook with the ACTUAL code inline** — `notebooks/05b_cnn.ipynb`, `notebooks/07_gradcam.ipynb`, and the 6.6 run added to `notebooks/06_robustness.ipynb`. NOT notebooks that only call `!python -m src...`: every module's code must be written out in cells, followed by the cells that run it (outputs empty).
  3. **A new section in `notebooks/full_project.ipynb`** containing the new stage's actual code inline (the full project notebook must always contain ALL project code, stage by stage, and run with "Run all").
  Both notebooks are **generated from `src/`** with **`tools/make_notebooks.py`** (`python tools/make_notebooks.py . notebooks`): extend it by adding a block for the new stage (module cells via `add("src/...")`, run cells via `code(...)`), its `DEP_MODULES`, `TITLES`, `FILES`, and append it to the `full` list. Check that the earlier notebooks come out unchanged. Never edit notebooks by hand, and **never use Colab's "File → Save a copy in GitHub"** (it once overwrote full_project.ipynb with an old version).
  4. **`IMPLEMENTATION_LOG.md`** updated: a table row (date, stage, files, author, test/evidence, commit) and a "Stage N records" section with every setting, decision and result. No time/hours tracking.
  5. Re-run `python tools/report_numbers.py` after any change to `results/` and commit `report/numbers.tex`.

## 6. Phase 2 — my stages, in this exact order (details in the guide)
**P2-1 Cross-review of Hana's code (Handoff 1 acceptance).** Fresh runtime → start cell → `!python tools/check_handoff1.py` must end with `… checks passed - READY for Habiba` (my seed fingerprint must match). Read the feature code (Stage 3), the models (5A), the runner and Detector interface (6). Log my questions and Hana's answers in `IMPLEMENTATION_LOG.md`.

**P2-2 Stage 5B — Reproduce the CIFAKE CNN** (T4 GPU).
- 5B.1 Read the paper; table of the best topology + training settings, and which are unstated → `docs/paper_settings.md`.
- 5B.2 Implement exactly → `src/models/cnn.py` (PyTorch, D1), including a **`CNNDetector`** wrapper (see §7).
- 5B.3 `src/train.py`: fixed seed, batching, early stopping on validation, save best weights to Drive `weights/`, and a **resumable checkpoint to Drive after every epoch** (a Colab disconnect costs at most one epoch).
- 5B.4 Train 3 seeds → `results/cnn_val.csv` (per seed + mean ± std, via the shared metrics); name the reference checkpoint (median seed, D10). Add the reference CNN's clean validation row to `results/val_results.csv` as model `cnn_reference`, split `val`.
- 5B.5 One line comparing to 92.98%, classified against D9, plus every assumed setting → `IMPLEMENTATION_LOG.md`.
- Also: tests in `tests/test_cnn.py` (output shapes, CNNDetector contract, resume from checkpoint), `docs/stage5b_viva_notes.md` (explain each layer), notebooks as in §5.

**P2-3 Stage 7 — Grad-CAM** (reference checkpoint).
- 7.1 Hand-written Grad-CAM with forward/backward hooks on the last conv layer, gradients of the class **logit** (not the softmax probability) → `src/explain/gradcam.py`.
- 7.2 Grid of 16 correct-real, 16 correct-fake, 16 misclassified **validation** images with heatmap overlay (upsampled to 32×32) → `results/fig_gradcam.png`.
- 7.3 Mean Grad-CAM map per class → `results/fig_gradcam_mean.png`.
- 7.4 Paragraph comparing with the paper's Grad-CAM findings → `results/gradcam_findings.md`. Mention the resolution limit (last conv map may be 4×4 or smaller).
- Also tests, `docs/stage7_viva_notes.md`, notebooks.

**P2-4 Stage 6.6 — Plug the CNN into the robustness runner.** In `src/eval/robustness.py` → `main()`, append the CNNDetector to the detector list (this one-line change is pre-agreed; anything else: ask Hana). Re-run `python -m src.eval.robustness` on validation with all three models → updated `results/val_robustness.csv` and the 4 figures; both sanity lines must say OK (clean = Stage 5A/5B validation accuracy exactly; JPEG Q100 within 1 point); `pytest tests/` still passes. Record the CNN's clean→Q50 drop next to the SVM's 5.83 points (validation preview of the hypothesis; the official answer comes from the test set in 8A). `docs/stage6_6_viva_notes.md`, notebooks.

**P2-5 Stage 10B.1 draft — Related work + methods** (CIFAKE paper, Frank et al. ICML 2020, Corvi et al. ICASSP 2023; the CNN and Grad-CAM), plain academic English, LaTeX in `report/sec_related_methods.tex`, numbers only through `\RN{...}` macros (extend `tools/report_numbers.py` for `cnn_val.csv` if needed), own the final `report/refs.bib` (Hana's is a draft; verify every field against the papers). Never invent citations.

**Handoff 2** (end of Phase 2) — complete the guide's Handoff 2 checklist: `docs/paper_settings.md`, `src/models/cnn.py` (+ CNNDetector), `src/train.py`, 3 seeds' weights in Drive with SHA-256, reference checkpoint named; `results/cnn_val.csv`, 5B.5 line in the log; Grad-CAM code + figures + findings; `val_robustness.csv` and curves with all three models; 10B.1 draft. Check: on a fresh runtime Hana can load all three models through the runner and reproduce `cnn_val.csv` for the reference checkpoint. Please write `tools/check_handoff2.py` (like `check_handoff1.py`) and `docs/handoff2.md` for Hana.

## 7. The Detector interface (Stage 6) that the CNN must follow
```python
class CNNDetector:
    name = "cnn_reference"            # exact name: gets the CNN colour/marker in the figures and the \RN{...@cnn@...} report keys
    def predict_proba(self, images):  # images: np.uint8 (N, 32, 32, 3) raw RGB  ->  np.ndarray P(fake), shape (N,), in [0, 1]
        ...                           # same normalisation as training, model.eval(), torch.no_grad(), batches, works on CPU and GPU
```
The runner passes only degraded **pixels**; each detector computes its own input from them. The existing detectors are loaded with `src.models.train.load_detectors(weights_dir)`.

## 8. Start now
Begin with **P2-1**: give me the Colab steps to run the Handoff 1 check on a fresh runtime, then help me review Stages 3, 5A and 6 (summarise what to read and what questions are worth asking Hana). Do not start Stage 5B until P2-1 is finished and logged.
