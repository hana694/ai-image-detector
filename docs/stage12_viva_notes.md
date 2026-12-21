# Stage 12 — Rehearsal, viva drills, submission (viva notes + record)

Owner: Hana leads, both present. Needs first: Stages 9, 10C, 11 (all pushed).
Done when: the README submission checklist is signed off by both.

**Outcome (2026-12-21):** `tools/check_submission.py` on Colab: 13 PASS, 3 WARN, 0 FAIL (commit 22b9e1a). By team decision
(Hana) the timed run-throughs and recorded drills were not carried out as recorded steps; sections 2 and 3 are kept
as a procedure and practice guide. The paper PDF was downloaded by Hana and is submitted with the other deliverables.

---

## 1. What Stage 12 is for

Nothing new is computed here. Stage 12 checks that the work can be **presented**, **defended** and **handed in**:

| Task | What | Where it is recorded |
|---|---|---|
| 12.1 | Two timed run-throughs of the talk, the live demo launched from a fresh Colab CPU runtime | section 2 below |
| 12.2 | Each member answers three what-happens-if questions on their own code | section 3 below |
| 12.3 | Each member answers two questions on the other's code | section 3 below |
| 12.4 | Every course pipeline stage and the four deliverables ticked | `README.md`, section "Submission checklist" |
| 12.5 | Submit the four deliverables through the course channel | section 4 below |

`tools/check_submission.py` checks automatically everything in 12.4 that a program can check (files present, test set
still locked and unchanged, report numbers complete, slides present, git clean and pushed). Run it before signing off.

---

## 2. Run-throughs (12.1)

**Before each run-through (fresh runtime):**
1. New Colab notebook → Runtime → Change runtime type → **CPU**. Do not reuse a runtime that already ran something.
2. Run the first cell of `notebooks/00_start.ipynb` (Drive, clone, pinned installs, CIFAKE unzip).
3. New cell: `%cd /content/ai-image-detector` then `!python app.py`. Wait for `models loaded and SHA-256 checked`
   and the `https://....gradio.live` link. Note the time from "Run" to link.
4. Open the link on the presenting laptop. Keep `slides/CIFAKE_slides.pptx` open in presenter view (notes visible).

**During:** one person times each slide against the timings in the speaker notes (total about 9:50). Slide 11 = live
demo: upload one gallery image, show the three verdicts, drag the JPEG slider until a fake flips to "Real".

**Fallback:** if the link does not appear or the demo hangs for more than 30 s, switch to the backup on slide 11
(screenshot, plus the slider GIF once recorded) and keep talking. Do not debug live.

**The backup GIF.** During run-through 1, record the JPEG slider on a fake image (screen recorder, about 10 s, quality
100 → 30) and insert it on slide 11 next to the screenshot.

| | Run-through 1 | Run-through 2 |
|---|---|---|
| Date | (fill in) | (fill in) |
| Full talk time (target 10:00, no rushing) | (fill in) | (fill in) |
| 7-minute cut time (target 7:00) | (fill in) | (fill in) |
| Fresh CPU runtime: time from start cell to demo link | (fill in) | (fill in) |
| Demo worked live? (yes / used backup) | (fill in) | (fill in) |
| Slides that ran long | (fill in) | (fill in) |
| Fixes made after this run | (fill in) | (fill in) |

---

## 3. Viva drills (12.2, 12.3)

Questions and model answers: `docs/viva_question_bank.md`. One person asks (reads the question and the code change
aloud); the other answers without looking. Mark each answer **OK** (complete, correct), **PARTLY** (re-read the answer
and the code) or **REDO** (ask again at the end of the session).

Rule from the bank: say "measured" only for effects labelled MEASURED; for EXPECTED effects say "we did not run this;
we expect…".

| Drill | Member | Question (bank number) | Result |
|---|---|---|---|
| 12.2 own code | Hana | (e.g. 1.3) | (fill in) |
| 12.2 own code | Hana | | |
| 12.2 own code | Hana | | |
| 12.2 own code | Habiba | (e.g. 4.4) | (fill in) |
| 12.2 own code | Habiba | | |
| 12.2 own code | Habiba | | |
| 12.3 other's code | Hana (on CNN / Grad-CAM) | | |
| 12.3 other's code | Hana (on CNN / Grad-CAM) | | |
| 12.3 other's code | Habiba (on FFT / SVM / JPEG) | | |
| 12.3 other's code | Habiba (on FFT / SVM / JPEG) | | |

Also do at least three of the general questions G1–G10 each. G6 (is the hypothesis really supported?) and G8 (is it
reproducible?) are the most likely examiner questions.

---

## 4. Submission (12.5)

The four required deliverables (D29):

| Deliverable | What to hand in | Where it is |
|---|---|---|
| 1. Complete project code | link to the GitHub repository at the final commit (or a zip of that commit) | `hana694/ai-image-detector`, final commit: (fill in) |
| 2. Final report | the PDF | `report/report.pdf` (compiled from `report/report.tex`; same file as the Overleaf build) |
| 3. Working demo | the launch procedure + the live demo at the presentation | `app.py`, README "Run the demo", slide 11 |
| 4. Reproduced paper | the paper itself | Bird & Lotfi, IEEE Access 12 (2024), doi:10.1109/ACCESS.2024.3356122 (arXiv:2303.14126) |

Before submitting:
1. `python tools/check_submission.py` → `ALL PASSED` (or only WARN lines you understand).
2. Final report PDF: compile on Overleaf from `report_overleaf.zip` (or use `report/report.pdf` from the repo) and
   check page count and that no red "??" appears.
3. The paper PDF: download it from arXiv or IEEE. Look at the licence line on its first page before committing a copy to
   the repository; if unsure, submit the citation and link only.
4. Submit through the course channel. Record below.

| Submitted | Date / time | By | Channel | Commit |
|---|---|---|---|---|
| (fill in) | | | | |

---

## 5. Sign-off

Stage 12 is complete when both have checked the README checklist and signed here.

- Hana: (name, date)
- Habiba: (name, date)
