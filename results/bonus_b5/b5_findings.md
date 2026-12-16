# Bonus B5 — validation-only experiment: findings

All numbers are on the 10,000 VALIDATION images; the CIFAKE test set was never used (run on 2026-12-16 on a T4). Sanity check: the 36 Core CNN rows were identical to the stored Stage 6.6 rows. Each model is the mean ± std of 3 seeds.

## 1. Result: the FFT channel does not help

| condition | Core CNN (RGB) | Hybrid CNN (RGB + FFT) | difference |
|---|---|---|---|
| clean | 93.85 ± 0.19 | 92.73 ± 0.17 | −1.12 |
| JPEG Q95 / Q90 / Q75 | 93.72 / 93.68 / 93.79 | 92.67 / 92.66 / 92.71 | about −1.05 |
| JPEG Q50 | 88.58 ± 0.93 | 87.50 ± 0.50 | −1.09 |
| clean→Q50 drop (points) | 5.26 ± 0.97 | 5.23 ± 0.63 | −0.03 |
| resize ×0.75 / ×0.5 | 67.14 / 63.09 | 58.46 / 52.29 | −8.7 / −10.8 |
| blur σ 0.5 / 1.0 | 77.79 / 62.96 | 70.25 / 52.26 | −7.5 / −10.7 |
| noise σ 2 / 5 | 93.65 / 93.31 | 92.77 / 91.72 | −0.9 / −1.6 |

**Verdict by the rule fixed before the run (viva notes section 4):**
- **Clean accuracy: the hybrid is worse.** The 1.12-point loss is about 6 times the larger seed std (0.19), and every hybrid seed (92.56–92.89) is below every Core seed (93.63–93.97).
- **JPEG robustness: no change.** The Q50 drop is 5.23 vs 5.26 points, well within seed noise. The hybrid is about 1 point lower at every JPEG quality, which is simply its clean deficit carried along. My expectation that it would be *less* robust to JPEG was wrong.
- **Side effect: much more fragile under low-pass attacks.** Under resize and blur the hybrid loses a further 7.5 to 10.8 points, and its AUC falls with it: at resize ×0.5 it is 0.62 vs 0.80, and at blur σ 1 it is 0.62 vs 0.79. In other words, it can barely rank images any more, so the damage is not just a shifted threshold.

## 2. Interpretation
- **It overfits sooner.** The hybrid reached its best validation loss at epochs 4–5 (Core: 7–8). After that its training accuracy kept rising to about 96–97% while validation loss climbed. Given the global spectrum directly, the network fits training-set patterns faster. The extra input makes learning *easier* but generalises slightly *worse*.
- **It leans more on high frequencies.** Resize and blur remove exactly the fine detail the spectrum channel summarises, so a model that relies more on that channel breaks harder. JPEG Q50 at 32×32 affects the hybrid no more than the Core CNN.
- **This fits the rest of the project.**
  - B4: making the CNN *less* dependent on fine detail (JPEG augmentation) improved its robustness, even to blur and resize.
  - B5: handing it *more* direct access to the high-frequency trace made it more fragile.
  - B3: that same trace is specific to the Stable Diffusion family.
  - Together, these suggest that leaning harder on the frequency trace buys little accuracy and costs robustness and generality.
- **A caveat on the conclusion.** This is one design, option 1: the spectrum as a 4th image channel, read by 3×3 convolutions and max-pooling. A spectrum is not an image (position = frequency), so a separate branch, for example the 16-ring radial profile fed to a small dense layer and merged before the classifier, might use the information better. We did not test that. The conclusion is "this hybrid does not help", not "frequency information cannot help a CNN".

## 3. Limits
- Validation only: the validation set was used before for tuning, so these are comparisons on the same images, not estimates for new data.
- 3 seeds per model; one architecture variant; no hyper-parameter search for the hybrid (deliberately the Stage 5B settings, for a controlled comparison).
