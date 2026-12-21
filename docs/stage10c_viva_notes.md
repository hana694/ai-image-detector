# Stage 10C — Report assembly: what the report is and how to defend it

## What exists
- `report/report.tex` is the final report: title, abstract, then one file per section. `tests/test_report_numbers.py` checks that each section is included exactly once, in this order:

| # | File | Section | Where its content came from |
|---|---|---|---|
| 1 | `sec_intro.tex` | Introduction | **new (10C.1)**: motivation, the paper, the research question, contributions ("to our knowledge"), outline |
| 2 | `sec_related.tex` | Related Work | 10B.1 |
| 3 | `sec_data.tex` | Problem and Data | **new (10C.1)**: task, CIFAKE, file-format check, splits, test rule |
| 4 | `sec_methods.tex` | Methodology | 10B.2 protocol and detectors, 10B.1 CNN and Grad-CAM method, degradations |
| 5 | `sec_experiments.tex` | Experiments (validation) | frequency analysis, clean val results, CNN reproduction check, ablation, val robustness, Grad-CAM observations |
| 6 | `sec_results.tex` | Results (test set) | 8A test tables, the answer to the research question |
| 7 | `sec_failure.tex` | Failure Analysis | val failure modes + 8B on test |
| 8 | `sec_bonus.tex` | Additional Experiments | B4, B3, B5 |
| 9 | `sec_repro.tex` | Reproducibility | 10A |
| 10 | `sec_conclusion.tex` | Limitations + Conclusion | **new (10C.3)**, plus the code-availability and AI-assistance statements (D24) |

- The order follows the course structure (guide 10C "Done when": intro, related work, methodology, experiments, results, failure analysis, conclusion). Bonus and reproducibility sections sit between failure analysis and conclusion.
- The old 10B files (`sec_related_methods.tex`, `draft_10B*.tex`) were split into the new files and deleted, so no text exists twice. Their history stays in git (ff4bd41).
- PDF: 22 pages, compiled locally with TeX Live, 0 undefined references, 0 red "??". `report_overleaf.zip` (project files) = the report sources + only the 20 figures the report uses, and it compiles on its own.

## 1. "Merge into one voice" (10C.2): what was changed
- **Methods vs results.** The two drafts each mixed methods with results. Methods now describe *how* (protocol, detectors, CNN settings, Grad-CAM, degradations) and Experiments/Results report *what came out*.
- **Cross-references.** The old "this section" references were rewritten to point at the right section.
- **One fact corrected while merging.** The draft said "*every* CIFAKE file is JPEG Q75". Stage 1.5 checked a random sample of 200 files (100 per class), so the text now says exactly that.

## 2. Limitations (10C.3): the four the guide names
1. **32×32:** JPEG block = 1/4 of the width, 16 spectrum rings, 13×13 Grad-CAM. Outside photos fail in the demo, but this was only an informal try, and the report says so.
2. **One generator:** SD 1.4 only. B3 shows the trace is SD-family specific.
3. **CIFAR-10 categories:** the same 10 objects. Error rates differ strongly by category.
4. **File-format confound:** the *format* is ruled out (both classes Q75, 4:2:0, ~924 vs 933 bytes). The *processing history* is not: real images were already 32×32 in CIFAR-10, while fakes were rendered at 512 and downscaled, by a procedure we don't know. Part of the high-frequency difference may come from that. We say we could not separate the two.

## 3. Checking every number (10C.4)
- Every number in the report is `\RN{key}`. 1,773 keys, each with its source file and row in `report/numbers_list.md`.
- **The tests fail if:**
  - a key used anywhere in the report is missing;
  - a `\ref` has no `\label`, or a label appears twice;
  - a `\cite` is not in refs.bib;
  - the test, hypothesis, 8B, bonus or 10A key numbers differ from a recomputation from their CSVs.
- **Approximate words typed in prose were checked by hand against the CSVs:** "about 0.3 points" (Q100–Q75), "8–10 points" (ablation), "4–5 points" (baseline under low-pass), "more than three times" (Q50 drops).
- **Not checkable by code:** claims about the papers. These were re-checked against the sources: Wang 2020 augmentation; GenImage, where Wukong is *not* called SD-based; the CIFAKE generation details.

## Likely viva questions
- *What is your main contribution?* A pre-registered comparison of a classical frequency-feature detector with the CIFAKE CNN under degradation. The answer: the CNN is better at every JPEG quality, and the SVM drops slightly more at Q50, which matches the prediction but weakly. Plus the explanation that both detectors read excess high-frequency energy, tested by three extra experiments. We say "to our knowledge" and do not claim any single method is new.
- *What is the weakest part of the report?* The hypothesis margin is small (+0.61, CI [+0.06, +1.13], one CNN seed drops more than the SVM). And the processing-history confound: we cannot tell how much of the "trace" is the generator and how much is the downscaling.
- *Why is the report so long?* There is no length limit (D28). Every stage contributes a result, and the guide asks us to keep all relevant method, results, analysis and limitations.
