# Stage 11 — Slides: what is in the deck and how to present it

## What exists
- `slides/CIFAKE_slides.pptx`: 11 slides, 16:9. It opens in PowerPoint and imports into Google Slides (D22): File → Import slides, or upload it to Drive and open it with Google Slides. Speaker notes with timings are in each slide's notes.
- **Every number on the slides** comes from the same generated keys as the report (`tools/report_numbers.py`). Nothing was typed by hand, so the slides and the report cannot disagree. Charts are native, editable charts, not pictures.
- **Images:**
  - The quiz and title tiles are cut from `results/fig_samples.png` (training images, never test).
  - The spectrum map is `results/fig_spectrum_diff.png`.
  - The Grad-CAM panel is cut from `results/fig_gradcam_mean.png`.
  - The demo backup is `docs/demo_screenshots/2_fake_dog_q100.png`.

## Slide plan (guide Stage 11 tasks 1–9, plus one slide for the bonuses)
| # | Slide | Message | Time (10-min talk) |
|---|---|---|---|
| 1 | Can you spot the AI-generated image? | the problem; 8 tiles, 4 fake (2, 4, 5, 8) | 0:40 |
| 2 | Quiz A–D | audience guesses; answer **B and D are fake** | 0:40 |
| 3 | Paper + what we add | 92.98% clean-only → our 4 additions + the research question | 0:50 |
| 4 | Data and pipeline | 120k, 32×32, same JPEG Q75; split → 3 detectors → degrade → evaluate | 0:50 |
| 5 | The traces exist | spectrum map + Cohen's d per ring (+0.95 at the top ring) | 0:55 |
| 6 | Three detectors vs paper | 67.42 / 89.42 / 93.47 vs 92.98 → reproduced | 0:45 |
| 7 | JPEG: the main finding | curve; answer "No"; drops 5.67 vs 5.06 ± 1.07 → supported, weakly | 1:15 |
| 8 | Why they fail | Grad-CAM + 3 failure modes (smooth fakes, resize, Q50) | 1:10 |
| 9 | Three extra experiments | B4, B3, B5 in one number each | 0:50 |
| 10 | What our results do not show | 4 limitations + reproducibility line | 0:40 |
| 11 | Live demo | upload → verdicts → JPEG slider flips the fake dog | 1:15 |
| | | **total** | **~9:50** |

**7-minute cut** (also written in the notes):
- Slide 2: skip the vote, just reveal.
- Slide 8: show only the three rows.
- Slide 9: one sentence.
- Slide 11: show only the slider.

## Guide "Avoid" rules, checked
- **No screenshots of tables.** The numbers are native charts or big stat callouts. The only screenshot is the demo backup.
- **No number without a sentence saying what it means.** Every stat card has its explanation next to it.

## Still to do (Hana, before Stage 12)
- **Record the backup GIF of the JPEG slider (Stage 9 / slide 11).** Run the demo in Colab, screen-record dragging the slider on the fake dog from Q100 to Q40, and insert the GIF on slide 11 in Google Slides.
- **Rehearse:** two timed run-throughs (Stage 12.1), one at 10 minutes and one with the 7-minute cut.

## Likely questions during the talk
- *Why is the answer "No" when your prediction was "supported"?* They are two different statements:
  - The **question** asked whether the SVM *stays more accurate*. It never is: the CNN leads by 3.9–4.7 points.
  - The **prediction** was that the SVM *loses more* at Q50. It does, but only by +0.61 points.
- *Why did you only use 32×32?* That is the dataset: CIFAKE is 32×32, like CIFAR-10. This is our first limitation.
