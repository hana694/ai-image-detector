# Bonus B5 — Hybrid CNN with an FFT channel: what the code does and how to defend it

> **Bonus B5 — validation-only experiment.** No B5 number comes from the test set, and B5 results are never mixed with the Stage 8A tables.

## What exists
- `src/bonus/b5_hybrid_fft.py`: the 4-channel network, its training (the Stage 5B loop), and the comparison with the Core CNN seeds through the Stage 6 runner on validation.
- `tests/test_b5.py` adds 5 tests (106 in total). They check that:
  - the 4th channel is identical to the Stage 3 spectrum;
  - the parameter count is right;
  - the normalisation is stored in the model and survives save/load;
  - the detector contract holds;
  - a resumed run equals an uninterrupted one;
  - the folder guard works;
  - the summary and the plot are produced.
- `notebooks/bonus_b5_hybrid_fft.ipynb` and the Bonus B5 section of `full_project.ipynb` (all code inline).

## 1. The question
Stage 4 found the REAL/FAKE difference in a **global** property: how much energy the whole image has at the highest frequencies. The reproduced CNN sees pixels through 3×3 filters and two poolings. Before the dense layer it only ever combines small neighbourhoods. It can learn local high-frequency detectors (edges, noise), but a whole-image frequency summary is not something it is built to compute. The SVM is given that summary directly (as its features). B5 asks: **if the CNN also gets the spectrum as an input, does it become more accurate, or more robust to JPEG?**

## 2. The design (the guide's option 1: 4 input channels)
- **Channels 1–3:** RGB / 255, exactly as the Core CNN.
- **Channel 4:** the centred log-magnitude spectrum of the grey image, `log(1 + |fftshift(fft2(Y))|)`, with Y the BT.601 grey image / 255. This is **exactly the quantity behind our FFT features** (Stage 3). A test checks it against `log_spectrum(preprocess(img))`.
  - The grey conversion reuses OpenCV's own values through a lookup table, so it is bit-identical to `preprocess`.
  - It is computed on the GPU for every batch, from whatever pixels the model receives. Under attack, it is the spectrum of the degraded image.
- **Standardisation per frequency position.** The raw log spectrum is about 6–7 at the centre (DC, the mean brightness) and about 0–2 at high frequencies. Without scaling, the network would mostly see DC. Each of the 32×32 positions is therefore standardised with the mean and std over the **training** images. Validation data is never used for this, so nothing about the evaluation images leaks into the model. The two 32×32 maps are stored inside the model (as buffers), so a saved model always normalises the same way.
- **Network:** the reproduced CifakeCNN, unchanged except that the first convolution has 4 input channels instead of 3. That adds 128 × 3 × 3 = 1,152 weights to the 155,777 of the reproduced CNN (+0.7%; counts printed by the run).
- **Training:** identical to Stage 5B: Keras-default Adam, batch 32, binary cross-entropy, early stopping on validation loss with patience 5, seeds 0/1/2, and the same shuffle order per epoch as the Core seeds. This is a controlled comparison: only the input changes.

## 3. What to be careful about (likely viva points)
- **A convolution on a spectrum is unusual.** In an image, the same pattern means the same thing anywhere; in a spectrum, *position = frequency*. The 3×3 filters still compare neighbouring frequencies, and the dense layer at the end sees *where* (at which frequency) a response is. So the network can use the "energy at high frequency" information. The guide's alternative, two branches merged before the classifier, would treat the spectrum more naturally, but it changes the architecture more. We chose the smaller change so that the comparison with the reproduced CNN stays clean.
- **The spectrum is redundant in theory.** It is computed from the same pixels. Any gain therefore means the explicit global representation is *easier to learn from*, not that the network receives new information.
- **Same evaluation as Core.** Validation images, threshold 0.5, the shared metrics, all 12 conditions. The Core CNN rows are re-scored and must equal the stored Stage 6.6 rows (sanity check), otherwise the run stops.
- **Validation only.** The validation set was used before for tuning (5A/5B), so these are comparisons on the same images, not estimates for new data.

## 4. Decision rule (fixed before the run)
- **Clean accuracy:** the hybrid is "better" only if its mean exceeds the Core mean by more than the larger of the two seed standard deviations. Otherwise the difference is "within seed noise".
- **JPEG robustness:** the same rule applied to the clean→Q50 drop.
- **Other attacks:** reported as side effects.
- **Expectation, written down before the run:** JPEG Q50 removes exactly the high frequencies the spectrum channel shows. So the hybrid could be *less* robust to JPEG if it leans on that channel. Either outcome is a finding.

## 5. Our actual results
Run on 2026-12-16 on a T4, validation only; the full text is in `results/bonus_b5/b5_findings.md`. Sanity check: 36 Core rows identical to the stored rows.
- **Training:** the hybrid seeds stopped early after 10, 9 and 10 epochs, with best epochs 5, 4 and 5 (Core: 7–8), at about 11 s per epoch. The best epochs come earlier and training accuracy climbs to 96–97% while validation loss rises, so it overfits sooner.
- **Clean accuracy:** 93.85 ± 0.19 → **92.73 ± 0.17** (−1.12). **Verdict: worse.** Every hybrid seed is below every Core seed.
- **JPEG:** Q50 88.58 → 87.50; drop 5.26 → **5.23**. **Verdict: no change.** My prediction that it would be *less* JPEG-robust was wrong.
- **Side effects:**
  - Resize and blur cost a further **−7.5 to −10.8** points, and AUC falls to about 0.62 (Core about 0.80) at resize ×0.5 and blur σ 1.
  - Noise is about the same as the clean deficit.
- **Why:** with the spectrum handed over directly, the network relies more on high-frequency energy. Low-pass attacks erase exactly that, and the faster fit generalises slightly worse.
- **Link to the other bonuses:**
  - B4: less reliance on fine detail gave more robustness.
  - B5: more reliance gave more fragility.
  - B3: the trace is a Stable Diffusion fingerprint.
- **Caveat:** this tests one design (spectrum as a 4th image channel). A separate frequency branch was not tested.
- **One-line answer for the viva:** "Giving the CNN the spectrum as a 4th channel made it 1.1 points less accurate. It did not change JPEG robustness, and it made the model much more fragile under blur and resize, because it leaned harder on the high-frequency trace."
