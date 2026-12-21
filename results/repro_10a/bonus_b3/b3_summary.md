## Bonus B3 — cross-generator test on external data (Tiny-GenImage; CIFAKE test set not used)

2,250 external images (Tiny-GenImage validation part, converted to 32x32 JPEG Q75 like CIFAKE). Frozen Core models, threshold 0.5. CIFAKE's fakes come from SD 1.4 only.

**Accuracy (%)**: for a generator = share of its fakes called FAKE (detection rate); for real = share called REAL. **AUC** = this generator's fakes vs the real images (0.5 = cannot tell them apart).

| generator | n | Baseline acc | SVM acc | CNN (3 seeds) acc | Baseline AUC | SVM AUC | CNN (3 seeds) AUC |
|---|---|---|---|---|---|---|---|
| Real (ImageNet) | 500 | 60.0 | 40.6 | 57.5 ± 3.5 | - | - | - |
| ADM | 250 | 58.4 | 52.4 | 30.4 ± 1.2 | 0.605 | 0.482 | 0.436 |
| BigGAN | 250 | 40.8 | 50.0 | 35.6 ± 5.4 | 0.522 | 0.455 | 0.447 |
| GLIDE | 250 | 36.4 | 55.6 | 37.5 ± 2.4 | 0.481 | 0.497 | 0.468 |
| Midjourney | 250 | 42.8 | 54.0 | 42.1 ± 3.2 | 0.526 | 0.465 | 0.491 |
| SD 1.5 | 250 | 45.2 | 92.4 | 81.7 ± 0.8 | 0.529 | 0.777 | 0.792 |
| VQDM | 250 | 36.8 | 64.0 | 30.3 ± 0.8 | 0.490 | 0.520 | 0.424 |
| Wukong | 250 | 43.2 | 88.0 | 83.3 ± 3.4 | 0.527 | 0.759 | 0.812 |
| all images | 2250 | 47.1 | 59.7 | 50.7 ± 1.0 | 0.526 | 0.565 | 0.553 |
