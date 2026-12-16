# P3-1 — Hana's cross-review of Habiba's code (5B, 7, 6.6)

Reviewed: commit 11f1abf (Handoff 2). Files read: `src/models/cnn.py`, `src/train.py`,
`src/explain/gradcam.py`, `src/eval/robustness.py` (6.6 changes), `tools/check_handoff2.py`,
`docs/paper_settings.md`, `results/gradcam_findings.md`, `report/sec_related_methods.tex`, `tools/report_numbers.py`.
Handoff 2 checks: run by Hana in a fresh runtime (result in IMPLEMENTATION_LOG, "P3-1 records").

## Checked, no change needed
- **CNN (5B):** architecture matches paper Table 2 (2 x Conv128, no dense layer, 155,777 parameters); Keras-style init and Adam eps 1e-7 stated as such; the 92.98% vs 93.55% (Fig. 5) question is already documented with table references in `docs/paper_settings.md`.
- **Training loop:** early stopping on validation loss only, resumable checkpoints, epoch order a function of (seed, epoch), `load_split_images` refuses test. Reference = median seed (D10) is seed 0.
- **CNNDetector:** same Detector interface as baseline/SVM (uint8 in, P(fake) out), eval mode, sha-checked weights.
- **6.6:** `main()` only appends the CNN; Stage 6 rows unchanged; 3-seed file separate (as agreed in P2-1 Q5).

## Questions for Habiba (answer under each, then copy the answers into the log)

**R1 — Grad-CAM pixel alignment (decide before 8A, because 8A writes the test Grad-CAM file).**
Cell j of the 13x13 conv2 map sees input pixels 2j .. 2j+7 (8x8 receptive field), centred at pixel 2j + 3.5,
so the 13 centres run from 3.5 to 27.5. `F.interpolate(..., size=32, mode="bilinear", align_corners=False)`
places cell 0 at pixel ~0.7 and cell 12 at ~30.3, i.e. the overlay is stretched about 3 px outward on each side
(about 10% of the image). Effects: the 32x32 overlays put border evidence on the outermost pixels although it comes
from pixels 0-7; `centre_share` (central 16x16 in the upsampled map) is computed on the stretched map.
The cell-level statements ("cell (0,0)", "top row 0.088 vs middle 0.138") are unaffected.
Proposed fix: sample the 13x13 map at s = (x - 3.5)/2 for each output pixel x (border clamp),
re-run Stage 7 on validation (minutes on a T4), re-run `report_numbers.py`, update `gradcam_findings.md`.
**Decision (Hana, 2026-12-16): fix before 8A.** Done in P3-1: `src/explain/geometry.py` (receptive-field centres +
resize matrix, 4 tests), `GradCAM.maps` uses it (+1 test); method text updated in gradcam_findings.md,
sec_related_methods.tex and stage7 viva notes; Stage 7 re-run on validation by Hana. Habiba: please confirm.
Answer:

**R2 — wording (rephrased by Hana in P3-1; Habiba please confirm) in `gradcam_findings.md` ("with valid convolutions the outer CAM cells also see fewer border pixels").**
Every conv2 cell sees a full 8x8 window inside the image. What is true is the opposite direction: pixel rows/columns 0-1
are seen by only one cell row/column, so the border pixels have fewer cells (less weight) than interior pixels.
Please rephrase. Answer:

**R3 — start-cell file count (your incident note).** Agreed: 00_start should check 120,000 files, not only that the
folder exists. Hana will change 00_start at 8A preparation unless you prefer to. Answer:

## Fixed by Hana in this step (P3-1 files)
- Q10 guard (agreed in P2-1, never pushed): `src/models/common.load_images` refuses `test/` files unless `allow_test=True`
  + `tests/test_models.py::test_load_images_refuses_test_folder` (71 tests). All current callers load train/val only.
- 10B.2: CNN Q50 sentence now uses the pre-registered quantity `robseed@mean/std@jpeg_q50@drop` (5.26 +/- 0.97),
  reference seed in brackets; "92.98% test accuracy" corrected (paper labels its tables validation).
- Citations: Haralick et al. 1973 (GLCM) and Platt 2000 (Platt scaling) added to refs.bib, each checked against a
  record (source written above the entry; Platt without pages because no checked source gives them).
- Q2 caveat (FFT without window -> border discontinuity energy on the axes) added to `results/frequency_findings.md`.
- Notebooks regenerated from src/ with `tools/make_notebooks.py`.
