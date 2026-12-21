# Bonus B3 — Cross-generator test: what the code does and how to defend it

> **Bonus B3 — external data.** The CIFAKE test set is not used. These numbers come from a different dataset and are never mixed with the Stage 8A tables.

## What exists
- `src/bonus/b3_cross_generator.py`: downloads a pinned version of Tiny-GenImage, builds a 2,250-image slice in CIFAKE's format, scores the frozen Core models per generator, and compares the frequency traces per generator.
- `tests/test_b3.py`: 7 tests, which brings the total to 101. They cover:
  - the conversion;
  - the fixed-seed sample;
  - the label/generator check;
  - the per-generator metrics;
  - the slice hash;
  - a full run on synthetic parquet files shaped like the real ones;
  - a generator missing from validation being filled from the train files.
- `notebooks/bonus_b3_cross_generator.ipynb` and the Bonus B3 section of `full_project.ipynb` (all code inline).

## 1. The question
CIFAKE's fakes all come from one generator, Stable Diffusion 1.4. A detector can learn "what SD 1.4 does" rather than "what generated images have in common". Corvi et al. (ICASSP 2023) found that detectors trained on one generator often fail on others. B3 checks whether this holds for our models, and whether the high-frequency trace from Stage 4 is a general sign of AI images or an SD fingerprint.

## 2. The data
- **Source.** Tiny-GenImage on Hugging Face (`TheKernel01/Tiny-GenImage`), a small version of GenImage (Zhu et al., NeurIPS 2023). We use its validation part, pinned to revision `89c4fe9e…`, so the same files are downloaded every time.
- **Licence.** CC BY-NC-SA 4.0. That is fine for a course project. The images never go into git; the converted slice lives in Drive.
- **Generators.** Generator ids come from the dataset card: 0 real (ImageNet photos), 1 ADM, 2 BigGAN, 3 GLIDE, 4 Midjourney, 5 SD 1.4, 6 SD 1.5, 7 VQDM, 8 Wukong. The run prints one original file name per generator, so the mapping can be checked.
- **Two built-in groups.**
  - **Control:** SD 1.5 (and, if it had been there, SD 1.4) is CIFAKE's own family. If the models fail even here, the problem is the change of domain (ImageNet photos instead of CIFAR), not the generator.
  - **Test:** the other 6 generators are the real cross-generator test. They span GANs (BigGAN), other diffusion models (ADM, GLIDE, VQDM, Wukong) and a commercial model (Midjourney).
- **There is no SD 1.4 in Tiny-GenImage at all.** The validation part has 3,500 real images and 500 for each of the other 7 generators, but SD 1.4 = 0. The code then searched all 14 train files for SD 1.4 rows (fine to use, because we train nothing) and also found 0. It reports this and leaves SD 1.4 out. **SD 1.5 is the control instead:** it is fine-tuned from SD 1.4 and uses the same image decoder. Final slice: 500 real + 7 × 250 = 2,250 images.
- **Slice.** 250 fakes per generator plus 500 real images, 2,250 in total (7 generators, SD 1.4 is absent). The sample is drawn with a fixed seed (3), and the guide asks for about 2,000. Real images get more samples because every generator is compared against them.

## 3. Into CIFAKE's format (the most important design decision)
Every image, real and fake, goes through the same steps: RGB → centre square crop → resize to 32×32 by area averaging → **JPEG Q75 with 4:2:0 subsampling**.
- **Why centre crop.** Squashing a non-square image would distort shapes; CIFAR images are square crops too.
- **Why area averaging.** Down-sampling a 512-pixel image to 32 pixels without averaging would alias, folding high frequencies into false patterns. That would corrupt exactly the frequency evidence we measure.
- **Why JPEG Q75.** Stage 1.5 showed that every CIFAKE image is JPEG Q75 4:2:0. Our models (and B4) showed that JPEG changes their decisions. GenImage has a **known format shortcut**: its real images are JPEG files, while many fakes are PNG. A detector could learn "has this image ever been JPEG-compressed" instead of "is it generated". Because both classes go through the same steps and the same Q75 encoding at the size our models see, they end up with the same format history. The original format of each image is still recorded (`b3_slice.csv`, `b3_manifest.json`), so the report can state the caveat honestly.
- **Limitation.** We don't know exactly how CIFAKE's authors down-sampled their images, so our conversion is close, not identical.

## 4. What we measure
- **Accuracy per generator at threshold 0.5.** For a generator, it is the share of its fakes called FAKE (the detection rate). For the real images, it is the share called REAL.
- **AUC per generator.** This generator's fakes against the B3 real images. It is threshold-free: can the model still **rank** these fakes above real photos, even when its 0.5 threshold no longer fits the new domain? A model can have a low detection rate and a high AUC; that would mean the evidence is still there, but the calibration moved.
- **CNN.** Mean ± std over the 3 seeds, as everywhere else in the project.
- **Frequency traces.** The 16-ring radial log spectrum (the exact Stage 3/4 code). For each generator we compute Cohen's d per ring between its fakes and the B3 real images. The CIFAKE training d (`frequency_stats.csv`) is drawn as a dashed reference line in every panel. If a generator's curve has CIFAKE's shape (rising towards high frequencies), the trace is shared. If it is flat or negative, the trace is generator-specific.

## 5. What it does not do
- **No retraining.** These are the frozen Core models; we test them, we don't fix them.
- **No CIFAKE test images.**
- **Not a general claim.** 250 images per generator give a 95% interval of about ±6 points on a detection rate.

## Likely viva questions
- *Why is it fair to compare 32×32 ImageNet crops with CIFAKE?* Both sides of the comparison (real and fake) went through identical steps into CIFAKE's own format, and the SD 1.4/1.5 control separates "new domain" from "new generator".
- *Why not use the train part of Tiny-GenImage?* We are not training anything, and validation is enough for 2,250 images. Using one fixed part with a pinned revision makes the slice reproducible.
- *What about the PNG/JPEG shortcut?* Section 3: the common Q75 encoding removes it at 32×32, and the original formats are logged.
- *What would "generator-specific" mean for the SVM?* Its features *are* the frequency trace. If a generator does not leave CIFAKE's trace, the SVM has nothing to detect, and its AUC should fall towards 0.5 for that generator.

## 6. Our actual results
Run on 2026-12-16; the full text is in `results/bonus_b3/b3_findings.md`. The slice has 2,250 images (500 real + 7 × 250); SD 1.4 is not in the dataset.
- **Overall: no generalisation.** On all images, the SVM reaches 59.7% (AUC 0.57) and the CNN 50.3 ± 1.4% (AUC 0.56). That is chance level.
- **The SD family is still detected.**
  - SD 1.5: SVM 92.4% (AUC 0.78), CNN 82.4% (AUC 0.79).
  - Wukong (GenImage calls it diffusion-based and reports that SD-trained detectors transfer to it; it does not say SD-based, so we say "closely related"): SVM 88.0%, CNN 83.5% (AUC 0.76 / 0.82).
- **Other generators: nothing.** For ADM, BigGAN, GLIDE, Midjourney and VQDM, every AUC is between 0.42 and 0.52, and the CNN detects only 26–39% of them.
  - The SVM's 50–64% is not detection: it calls 59% of the real photos FAKE too.
- **Frequency trace: generator-specific.** In the top band (rings 13–15), d is +0.34 for SD 1.5 and +0.65 for Wukong, the same direction as CIFAKE's +0.87. For all other generators it is negative, from −0.17 to −1.00: those fakes have *less* fine detail than real photos. The trace our models learned is a Stable Diffusion fingerprint, not a general sign of AI images.
- **Why it is not only the domain change.** Real ImageNet photos are harder for the models (CNN real accuracy 58.8%), but SD 1.5 and Wukong fakes in the same domain still get AUC of about 0.8. So the failure on the other generators is about the generator. This matches Corvi et al. (2023).
- **One-line answer for the viva:** "Our detectors recognise SD 1.5 fakes and the closely related Wukong even on new images, but they are at chance on the other five generators. The high-frequency trace they rely on is specific to the SD family, and some generators show the opposite trace."
