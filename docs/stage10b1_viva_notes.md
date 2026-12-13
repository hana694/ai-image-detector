# Stage 10B.1 (P2-5) — Related work, methods and references: what was written and how to defend it

## What this stage delivers
- `report/sec_related_methods.tex`: Section "Related Work" (Frank et al., Corvi et al., CIFAKE, what this project adds) and Section "Methods" (reproduced CNN, Grad-CAM, the CNN in the robustness test). Validation numbers only; no test image was opened.
- `report/refs.bib`: the **final** reference list (8 entries). Hana's draft had 3 entries without pages or DOIs; every field is now checked against the publisher's or authors' own record, and the source is written above each entry.
- `tools/report_numbers.py`: extended (309 → 504 numbers) for `cnn_val.csv`, `cnn_models.json`, `gradcam_stats.csv`, `val_robustness_cnn_seeds.csv`, the paper's own figures and the hypothesis margin.
- `report/draft_10B1.tex`: wrapper that compiles 10B.1 **and** Hana's 10B.2 together, so every `\ref` and `\cite` resolves. Compiled locally with pdflatex + bibtex: 0 undefined references, 0 undefined citations, 0 overfull boxes; the only red `??` are the five `test@...` keys in 10B.2, which Stage 8A fills.
- `tests/test_report_numbers.py`: 5 tests (below). Full suite: 70 tests.
- No stage notebook: this stage adds no `src/` code (Hana's 10B.2 draft had none either). The Colab cell only runs `tools/report_numbers.py`.

## 1. Why every number is a macro
The guide forbids retyping numbers. `\RN{key}` is defined in the generated `report/numbers.tex`; `report/numbers_list.md` lists every key with its value and the file (and row) it came from. A key that does not exist prints a red **??**, so a missing or renamed result can't go unnoticed. If a result file changes, re-running the script updates the whole report.

**The paper's numbers** (92.98, 94.8, 90.9, 92.8) are not our results, so they are not in a CSV. They are typed **once**, in `PAPER_CNN` in `tools/report_numbers.py`, with the table they come from, and used as `\RN{paper@cnn@...}`. The gap to the paper (`cnnval@gap`, +0.87) is computed, not typed.

## 2. New keys (all from validation files)
| Keys | Source | Example |
|---|---|---|
| `cnnval@s0/s1/s2@acc/prec/rec/f1/auc/bestepoch/epochs` | cnn_val.csv, seed rows | `cnnval@s0@acc` = 93.94 |
| `cnnval@mean@...`, `cnnval@std@...` | cnn_val.csv, cnn_mean / cnn_std rows | 93.85 ± 0.19 |
| `cnnval@gap` | mean accuracy − 92.98 | +0.87 |
| `cnn@params/refseed/batch/lr/eps/patience/maxepochs/nseeds` | cnn_models.json | 155,777; seed 0; 32; 0.001; 10⁻⁷; 5; 50; 3 |
| `gc@<group>@n/pfake/centre/centrepred/empty` | gradcam_stats.csv (groups allreal, allfake, correctreal, correctfake, realcalledfake, fakecalledreal) | centre share 0.257 vs 0.271 |
| `robseed@s0/s1/s2@<attack>@acc/drop` | val_robustness_cnn_seeds.csv | Q50 drops 4.46 / 6.34 / 4.99 |
| `robseed@mean/std@<attack>@acc/drop` | same, over 3 seeds | Q50 drop 5.26 ± 0.97 |
| `hyp@val@q50@margin` | SVM Q50 drop − mean CNN Q50 drop | +0.57 |

**Std convention:** sample standard deviation (divide by n − 1), the same as the `cnn_std` row written in 5B. A test checks this.

## 3. The references: how each was verified (never invent a citation)
| Key | What it is | Checked against |
|---|---|---|
| bird2024cifake | Bird & Lotfi, IEEE Access 12, 15642–15650, 2024, DOI 10.1109/ACCESS.2024.3356122 | IEEE Access record (DOAJ index), arXiv 2303.14126 |
| frank2020frequency | Frank et al., ICML 2020, PMLR 119, 3247–3258 | PMLR page |
| corvi2023detection | Corvi et al., ICASSP 2023, 1–5, DOI 10.1109/ICASSP49357.2023.10095167 | authors' project page (BibTeX), Univ. Naples record, arXiv 2211.00680 (author order incl. Nagano) |
| selvaraju2017gradcam | Selvaraju et al., ICCV 2017, 618–626 | CVF open-access page. Careful: some sites mix it up with the 2020 IJCV journal version (different DOI). We cite the ICCV paper. |
| krizhevsky2009learning | CIFAR-10 technical report, 2009 | title page of the report: **single author** (many BibTeX files wrongly add Hinton) |
| rombach2022high | Latent diffusion (Stable Diffusion's basis), CVPR 2022, 10684–10695 | CVF open-access page |
| kingma2015adam | Adam, ICLR 2015 | arXiv 1412.6980 + its DBLP venue link |
| glorot2010understanding | Glorot initialisation, AISTATS 2010, PMLR 9, 249–256 | PMLR page |

Why cite CIFAR-10 and latent diffusion: the report says where CIFAKE's two classes come from, so the sources have to be cited. Why Adam and Glorot: they are the two assumed settings that differ most from PyTorch's defaults. Hana's draft keys were kept, so `sec_experiments.tex` compiles unchanged.

## 4. Related work: the argument in four sentences
1. **Frank et al.** showed that GAN images have regular artefacts in the DCT spectrum (which they attribute to upsampling), that a linear model on DCT coefficients beats the same model on pixels, and that frequency classifiers were more robust than pixel classifiers to the perturbations they tested, except noise. Our FFT/residual features follow that idea.
2. **Corvi et al.** showed that diffusion models also leave spectral traces (weaker for some generators), that GAN-trained detectors transfer poorly, and that resizing + JPEG (social-network simulation) pushes accuracy to near chance while AUC stays acceptable. That's why we report AUC next to accuracy and test JPEG and resizing. They also used Platt calibration, as our SVM does.
3. **CIFAKE**: real = CIFAR-10, fake = Stable Diffusion 1.4 (prompts built from the 10 class names, 512 px downscaled to 32 px with bilinear interpolation). Best CNN 92.98%, plus Grad-CAM claims.
4. **The gap we fill**: the paper tests only clean images and only learned features. We add a classical frequency-feature detector, a robustness test and a pre-registered prediction.

Possible viva question: *"Your features are radial FFT averages; Frank used the full DCT. Is your detector the same as theirs?"* No. It follows the same idea with far fewer features (16 rings + 3 residual + 4 GLCM). P2-1 Q1 also notes that the radial average leaves out the vertical Nyquist row, where Stage 4 found a strong difference. That's a stated limitation.

## 5. Methods: decisions to defend
- **Which network?** The one behind the abstract's 92.98% (2 × Conv128, no dense layer), not the 93.55% Figure 5 network. The paper doesn't reconcile the two; we say so.
- **Stated vs assumed** (Table "Training settings"): every missing setting is set to the Keras default **explicitly**, because PyTorch's defaults differ (Kaiming init with non-zero bias; Adam ε 1e-8). Full list in `docs/paper_settings.md`.
- **Validation split** is our addition: early stopping needs data that isn't the test set. The paper describes only train/test, yet labels its tables "validation". So we compare on validation now and on test again in 8A.
- **3 seeds, median-seed reference**: one run can be lucky. The mean ± std is the claim; the reference CNN (seed 0, median accuracy) is used where one network is needed.
- **Reproduction check**: 93.85 ± 0.19 vs 92.98 → +0.87 → "reproduced" under the pre-fixed rule (within 3 points). Precision and recall vary more across seeds (± 0.73 and ± 1.05) than accuracy does: the seeds agree on *how many* images they get right, not on the trade-off between false alarms and misses.
- **Grad-CAM** written out as the equation (α = mean gradient; L = ReLU(Σ α A)). It uses the logit, not the probability, because the sigmoid flattens gradients for confident images. Layer = ReLU after conv 2 (13 × 13). FAKE score = z, REAL score = −z.
- **Centre share** is a coarse proxy for "object vs background" (no object masks in CIFAKE); 0.25 = evenly spread.
- **Robustness**: the CNN goes through the same runner and the same degraded pixels. The hypothesis uses the **mean over 3 seeds**, as pre-registered.

## 6. Honest wording of the validation preview
SVM Q50 drop 5.83 vs CNN mean 5.26 ± 0.97 → margin +0.57 in the predicted direction, but **smaller than the seed spread**. The text calls this "weak evidence" and leaves the verdict to the single test run (8A). Don't claim the hypothesis is supported before 8A.

## 7. Notes for Hana (her 10B.2, not changed here)
- In "Test-set results", the sentence on the CNN's validation drop uses `\RN{rob@cnn@jpeg_q50@drop}` (reference seed, 4.46). The pre-registered rule uses the 3-seed mean: `\RN{robseed@mean@jpeg_q50@drop}` (5.26) ± `\RN{robseed@std@jpeg_q50@drop}`. Suggest switching to that or adding it.
- "Platt scaling" and "GLCM" appear without a citation. If she wants them cited, the entries must be checked the same way before they go into refs.bib.
- `draft_10B2.tex` still works on its own; `draft_10B1.tex` compiles both sections together.

## 8. Tests (`tests/test_report_numbers.py`)
1. Keys are unique; the CNN mean and std recomputed from the seed rows match the macros; the parameter count is 155,777.
2. The seed-drop mean/std and the hypothesis margin match a recomputation from the CSVs.
3. Every `\RN{key}` in 10B.1 exists (no red ?? in this section).
4. In 10B.2 only `test@...` keys are missing (Stage 8A).
5. Every `\cite` key in `report/*.tex` is defined in `refs.bib`.
