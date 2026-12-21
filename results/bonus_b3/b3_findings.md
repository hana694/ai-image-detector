# Bonus B3 — cross-generator test: findings

External data (Tiny-GenImage, revision 89c4fe9e), run 2026-12-16. The CIFAKE test set is not used. Frozen Core models, threshold 0.5. The slice has 2,250 images: 500 real ImageNet photos and 250 from each of 7 generators, all converted to 32×32 JPEG Q75 like CIFAKE.

**SD 1.4 is missing.** The dataset contains no SD 1.4 images at all: 0 in the validation part, and 0 in all 14 train files. SD 1.5, which is fine-tuned from SD 1.4 and uses the same image decoder, is therefore the "CIFAKE family" control.

## 1. Per-generator results

| generator | Baseline acc | SVM acc | CNN acc (3 seeds) | SVM AUC | CNN AUC |
|---|---|---|---|---|---|
| Real (ImageNet), called REAL | 59.6 | 40.6 | 58.8 ± 2.6 | – | – |
| SD 1.5 | 45.2 | **92.4** | **82.4 ± 1.4** | **0.777** | **0.794** |
| Wukong | 43.2 | **88.0** | **83.5 ± 2.2** | **0.759** | **0.815** |
| ADM | 58.8 | 52.4 | 30.0 ± 3.4 | 0.482 | 0.439 |
| BigGAN | 40.4 | 50.0 | 36.1 ± 3.8 | 0.455 | 0.458 |
| GLIDE | 37.6 | 55.6 | 37.3 ± 3.1 | 0.497 | 0.472 |
| Midjourney | 43.2 | 54.0 | 39.1 ± 3.7 | 0.465 | 0.493 |
| VQDM | 36.4 | 64.0 | 26.5 ± 1.8 | 0.520 | 0.416 |
| all images | 47.1 | 59.7 | 50.3 ± 1.4 | 0.565 | 0.555 |

Accuracy for a generator is the share of its fakes called FAKE; for real images it is the share called REAL. AUC compares each generator's fakes against the real images, where 0.5 means the model cannot tell them apart. The baseline has AUC 0.48–0.60 for every generator (full table in `b3_summary.md`).

- **The CIFAKE detectors do not generalise across generators.** Over all images, both learned detectors are at chance (SVM 59.7%, CNN 50.3%, AUC about 0.56).
- **The Stable Diffusion family is still detected.**
  - SD 1.5 and Wukong are recognised by both learned models (detection 82–92%, AUC 0.76–0.82).
  - Wukong: the GenImage paper (Zhu et al., 2023) describes it only as a diffusion-based text-to-image model, and reports that detectors trained on Stable Diffusion transfer well to it. It does not say Wukong uses Stable Diffusion's architecture, so we call it "closely related", not "SD-based" (checked at Stage 10B).
- **The other five are not detected at all.**
  - For ADM, BigGAN, GLIDE, Midjourney and VQDM, every AUC lies between 0.42 and 0.52. The models cannot rank these fakes above real photos, whatever threshold is used.
  - For the CNN the AUC is even slightly below 0.5: these fakes look *more real* to it than the ImageNet photos do.
  - The SVM's detection rates of 50–64% are not real detections. It calls 59% of the *real* photos FAKE as well (real accuracy 40.6%), so it is simply leaning towards FAKE on this new kind of image.
- **This is not just "new kind of photos".**
  - Real accuracy does fall on ImageNet photos (CNN 58.8% vs about 94% on CIFAKE), so part of the problem is the change of domain.
  - But SD 1.5 and Wukong fakes, which go through the same domain change, are still ranked well above real photos (AUC about 0.8), while the other generators are not.
  - So the failure is mainly **generator-specific**, which is the result Corvi et al. (ICASSP 2023) report for larger detectors.

## 2. Are the frequency traces generator-specific? (the paragraph the guide asks for)
Yes. In CIFAKE, fakes carry *more* high-frequency energy than real images: Cohen's d rises with frequency to +0.87 in rings 13–15 (Stage 4). On the external images, only SD 1.5 and the closely related Wukong show this trace (`fig_b3_radial_d.png`, top band rings 13–15):
- **Same trace as CIFAKE:** SD 1.5 (d = +0.34) and Wukong (+0.65). Their curves rise with frequency, like CIFAKE's.
- **The opposite trace:** ADM −0.41, BigGAN −0.50, GLIDE −0.32, Midjourney −0.17 and VQDM −1.00. These fakes have *less* fine detail than the real photos.

The high-frequency excess our SVM and CNN learned from CIFAKE is therefore not a general sign of "AI-generated". It is a fingerprint of the Stable Diffusion family (plausibly its image decoder), and other generators leave a different, often opposite, trace. This also explains the detection results: a model that looks for extra high-frequency energy will call low-detail fakes (VQDM, ADM) REAL, which is exactly what the CNN does (detection 26–30%).

## 3. Limits
- **No SD 1.4 in the dataset.** SD 1.5 stands in as the control.
- **Real images differ.** B3's real images are ImageNet photos, while CIFAKE's are CIFAR-10. We down-sampled them ourselves (centre crop, area resize, Q75), and CIFAKE's exact down-sampling is unknown.
- **Sampling error.** 250 images per generator gives about ±6 points (95%) on each detection rate.
- **Format history.** Originally, all real images were JPEG and all fakes were PNG (`b3_manifest.json`). The common Q75 re-encoding at 32×32 gives both classes the same format history, but a residual effect of the original JPEG compression on the real photos cannot be ruled out completely.
