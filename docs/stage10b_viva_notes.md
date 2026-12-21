# Stage 10B — Final report sections (10B.1 related work + methods, 10B.2 experiments + results)

## What exists
- `report/sec_related_methods.tex` (10B.1) and `report/sec_experiments.tex` (10B.2) are the two final sections. `report/draft_10B.tex` compiles them together (18 pages locally); Stage 10C wraps them into `report.tex` with the introduction, data section and conclusion.
- `tools/report_numbers.py` turns the result files into LaTeX macros: `report/numbers.tex` (1,763 numbers) and `report/numbers_list.md` (every key, its value and the file and row it came from). Every number in the text is `\RN{key}`, and a missing key prints a red **??**.
- `tests/test_report_numbers.py` (7 tests) fails if **any** `\RN{key}` used in either section is missing, if a `\cite` key is not in `refs.bib`, or if the test-set, hypothesis, 8B, bonus or 10A numbers disagree with their files.
- `notebooks/10b_report_numbers.ipynb` (and a `full_project` section) has the generator inline and runs it. It reads files only: no model, no image.

## 1. What changed from the drafts
- **New in 10B.2:** test-set results (8A), the answer to the research question, the failure analysis on test (8B), the three bonus experiments (B4, B3, B5), reproducibility (10A), and a longer limitations paragraph.
- **The four [bracketed] wordings were resolved:**
  - The downsampling cause and the noise explanation are labelled "not tested".
  - The JPEG Q50 "block artefacts" explanation is now backed by 8B (the error direction flips to REAL→FAKE) and by B4 (augmentation removes those false alarms).
- **10B.1:** a related-work paragraph on Wang et al. (CVPR 2020, blur/JPEG augmentation) and GenImage (Zhu et al., NeurIPS 2023 Datasets & Benchmarks), both checked against the papers. The validation robustness subsection now points to the test verdict.
- **Two claims checked before keeping them:**
  - "REAL evidence strongest along the top border" (Grad-CAM). True in the native 13×13 mean map, top row.
  - "Wukong is Stable-Diffusion-type." **Not** stated in GenImage. The paper only calls it diffusion-based and reports that SD-trained detectors transfer to it. So the report says "closely related", not "SD-based".

## 2. The research question answer (the sentence to know by heart)
- **Prediction (pre-registered):** the SVM loses more accuracy than the CNN from clean to JPEG Q50.
- **Test result:** SVM 5.67 vs CNN 5.06 ± 1.07 points (margin +0.61), so the prediction is **supported**, but weakly. The margin is smaller than the CNN seed spread, 1 of the 3 seeds alone drops more than the SVM, and the bootstrap 95% interval is [+0.06, +1.13].
- **Direct answer to "does the SVM stay more accurate?":** **No.** The CNN is 3.9–4.7 points more accurate at every JPEG quality and under every degradation.
- **Why +0.61 and not the +0.60 in `tables.md`:** the 8A table subtracts accuracies already rounded to two decimals. The rule uses the unrounded drops. Both are stated in the report; the hashed 8A file is not edited.

## 3. Why every number is a macro
The guide says: "every number cites a file" and "Avoid: retyping numbers".
- A macro cannot drift from its CSV.
- `numbers_list.md` gives the source of any number an examiner points at.
- If a result file changes, re-running the generator updates the whole report, and the tests fail on any missing number.

## Likely viva questions
- *Your reproduction script says NOT REPRODUCED. How can you say the paper is reproduced?* Two different checks:
  - **D9:** our CNN vs the paper's 92.98%. Reproduced: test +0.49 points, within ±3.
  - **10A:** our own pipeline re-run from scratch, under a strict file-by-file rule. The classical part is exact. The GPU CNN moves within seed variation (93.81 ± 0.31 vs 93.85 ± 0.19 on validation), and every conclusion holds.
- *Isn't +0.61 within noise? Why call it supported?* The rule fixed in advance is "SVM drop > CNN mean drop", and it holds. We also say plainly that the margin is smaller than the seed spread, so the evidence is weak. We did not change the rule after seeing the result.
- *Why are bonus numbers on validation, not test?* The test set had one official use (8A). B4 and B5 compare models on the same validation images. B3 uses external data.
- *Which claim in the report is the least certain?* The causal stories: why fakes have extra high-frequency detail (the downsampling guess is not tested), and why noise barely affects the SVM. Both are labelled as untested in the text.
- *How do you know a number in the PDF is right?* Find its key in `numbers_list.md`, which names the CSV and row. The tests recompute the key results from those files.
