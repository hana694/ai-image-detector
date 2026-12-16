## Bonus B3 — cross-generator test on external data (Tiny-GenImage; CIFAKE test set not used)

2,250 external images (Tiny-GenImage validation part, converted to 32x32 JPEG Q75 like CIFAKE). Frozen Core models, threshold 0.5. CIFAKE's fakes come from SD 1.4 only.

**Accuracy (%)**: for a generator = share of its fakes called FAKE (detection rate); for real = share called REAL. **AUC** = this generator's fakes vs the real images (0.5 = cannot tell them apart).

| generator | n | Baseline acc | SVM acc | CNN (3 seeds) acc | Baseline AUC | SVM AUC | CNN (3 seeds) AUC |
|---|---|---|---|---|---|---|---|
| Real (ImageNet) | 500 | 59.6 | 40.6 | 58.8 ± 2.6 | - | - | - |
| ADM | 250 | 58.8 | 52.4 | 30.0 ± 3.4 | 0.604 | 0.482 | 0.439 |
| BigGAN | 250 | 40.4 | 50.0 | 36.1 ± 3.8 | 0.522 | 0.455 | 0.458 |
| GLIDE | 250 | 37.6 | 55.6 | 37.3 ± 3.1 | 0.480 | 0.497 | 0.472 |
| Midjourney | 250 | 43.2 | 54.0 | 39.1 ± 3.7 | 0.525 | 0.465 | 0.493 |
| SD 1.5 | 250 | 45.2 | 92.4 | 82.4 ± 1.4 | 0.528 | 0.777 | 0.794 |
| VQDM | 250 | 36.4 | 64.0 | 26.5 ± 1.8 | 0.489 | 0.520 | 0.416 |
| Wukong | 250 | 43.2 | 88.0 | 83.5 ± 2.2 | 0.526 | 0.759 | 0.815 |
| all images | 2250 | 47.1 | 59.7 | 50.3 ± 1.4 | 0.525 | 0.565 | 0.555 |
