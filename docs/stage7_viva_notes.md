# Stage 7 — Grad-CAM explainability: what the code does and how to defend it

## What exists
- `src/explain/gradcam.py` — the hand-written `GradCAM` class (hooks), `centre_share`, the fixed image selection, both figures, and `main()`.
- `tests/test_gradcam.py` — 5 tests: shapes and range, hooks removed, agreement with a direct `torch.autograd.grad` computation, REAL/FAKE maps are complementary, centre share, fixed selection.
- `results/fig_gradcam.png` (7.2), `results/fig_gradcam_mean.png` (7.3), `results/gradcam_stats.csv`, `results/gradcam_selection.csv`, `results/gradcam_findings.md` (7.4).
- `notebooks/07_gradcam.ipynb` and the Stage 7 section of `full_project.ipynb` (all code inline).

## 1. What Grad-CAM answers
"Which regions of this image pushed the network towards the class it chose?" It is the explainability method the CIFAKE paper uses (Selvaraju et al., 2017), so Stage 7 reproduces the paper's XAI part with our own reproduced CNN.

## 2. How it works, step by step (our network)
1. **Forward pass.** A *forward hook* on the ReLU after the second convolution stores its output: 128 feature maps of 13×13 (`A_k`). This is "the last convolutional layer" (in Keras, `Conv2D(activation='relu')` outputs the activated map, so we hook after the ReLU).
2. **Backward pass from the class score.** A *tensor hook* stores the gradient ∂score/∂A_k, i.e. how much the score would change if each position of each map grew a little.
3. **Channel weights.** α_k = the mean of that gradient over the 13×13 positions (global average pooling). α_k says how important map k is for the class.
4. **Weighted sum + ReLU.** CAM = ReLU(Σ_k α_k A_k), a 13×13 map. The ReLU keeps only regions that *increase* the class score.
5. **Upsample and normalise.** Each 13×13 cell is put back over the pixels it looks at (`src/explain/geometry.py`, P3-1 fix): cell j sees pixels 2j … 2j+7, centre 2j + 3.5, so centres run 3.5 … 27.5; pixels in between are linearly interpolated, pixels 0–3 and 28–31 take the nearest cell. Then divided by the maximum so every map lies in [0, 1].

**Hooks** are functions PyTorch calls automatically during the forward/backward pass; they let us read internal activations and gradients without changing the network. We remove the hook after every call (`try/finally`), so the model is left exactly as it was (tested).

## 3. Why the logit, not the probability (7.1)
Our network has one output z = logit of FAKE; P(fake) = sigmoid(z). The score for FAKE is z, the score for REAL is −z (because P(real) = 1 − sigmoid(z) = sigmoid(−z)). The sigmoid flattens out near 0 and 1, so for confidently classified images its gradient is almost zero and the map would be nearly empty or dominated by noise. The logit has no such saturation. Consequence of the single output: the REAL map and the FAKE map are mirror images before the ReLU, so where one is positive the other is zero (`test_real_and_fake_maps_are_complementary`).

## 4. Which class is explained
- **Grid (7.2): the predicted class** — what the network itself used for its decision. For misclassified images this shows *why it went wrong* (e.g. which region made it call a real photo fake).
- **Means (7.3): each image's true class**, over all 10,000 validation images — "what does evidence for REAL / for FAKE look like on average".
- A misclassified image still has a **non-empty true-class map** (0 of 606 were empty): the weighted sum is positive in some regions (local evidence for the correct class) even though the total score favours the wrong class. `gradcam_stats.csv` counts empty maps as `empty_maps`.

## 5. Image selection (7.2)
16 correctly classified REAL, 16 correctly classified FAKE, 16 misclassified (half real-called-fake, half fake-called-real), drawn at random with a fixed seed (42) from the validation set and listed in `gradcam_selection.csv`, so the figure is reproducible and not hand-picked.

## 6. Resolution limit (must be said in the report)
The last conv map is **13×13** for a 32×32 input (32 → 30 → 15 → 13). One CAM cell covers about 2.5×2.5 pixels and each cell's receptive field is 8×8 pixels, so neighbouring cells overlap. The map can say "upper-left region" but not "this pixel". Upsampling smooths the map; it does not add detail. (Better than a 4×4 map a deeper network would give, but still coarse; `fig_gradcam_mean.png` shows both 32×32 and native 13×13.)

## 7. Centre share (a number for the paper's claim)
The paper says the model "focuses on small visual imperfections in the background" and that for several classes "the object within the image has little to no class activation". CIFAR-10 objects are usually centred, so we measure the share of each map's mass in the central 16×16 (25% of the area): 0.25 = spread evenly, more = centre/object, less = border/background. This is a coarse proxy (we have no object masks) and is stated as such.

## 8. Our actual results (re-run on 2026-12-16 after the P3-1 alignment fix, Colab, reference CNN seed 0, 10,000 validation images; first run 2026-12-13)
| Group | n | mean P(fake) | centre share (true class) | centre share (predicted class) |
|---|---|---|---|---|
| all REAL | 5,000 | 0.075 | 0.256 | 0.257 |
| all FAKE | 5,000 | 0.904 | 0.304 | 0.306 |
| correct REAL | 4,748 | 0.038 | 0.255 | 0.255 |
| correct FAKE | 4,646 | 0.954 | 0.308 | 0.308 |
| REAL called FAKE | 252 | 0.770 | 0.276 | 0.295 |
| FAKE called REAL | 354 | 0.239 | 0.254 | 0.287 |

- Model check: accuracy 0.9394 on these images = `cnn_reference` in `val_results.csv` (same checkpoint, same path).
- **Single maps are sparse and local** (a few 1-3 cell hot spots), often on edges and high-contrast boundaries, sometimes on the object, sometimes beside it.
- **REAL evidence is diffuse** (mean map 0.18-0.22, strongest along the top border, peak at the top-left cell); **FAKE evidence is concentrated** (mean 0.09-0.14) and avoids the outer border; FAKE - REAL is negative everywhere, most at the border.
- **Centre share** 0.256 (REAL) vs 0.304 (FAKE): FAKE evidence is more central, not shifted to the background. Before the alignment fix FAKE was 0.274: the stretched overlay had moved evidence ~3 px outward, which mainly hid how central the FAKE evidence is. The 13×13 statistics (peak cell, row/column means) did not change, because the fix only affects the 32×32 resize.
- **Against the paper:** agrees that real-image evidence uses most of the image and fake-image evidence sits in select regions; only partly supports "imperfections in the background" (we have no object masks; centre share is a coarse proxy). Full text: `results/gradcam_findings.md`.
- No true-class map is empty, even for misclassified images.

Viva tip: if asked "does the network look at the background?" — answer with the centre-share numbers and the resolution limit, not with a single picture.

## Likely viva questions
1. *What is Grad-CAM in one sentence?* — A heat map of where the last conv layer's features, weighted by how much the class score depends on them, are active.
2. *Why the last convolutional layer?* — It has the most class-specific features while still keeping a spatial layout; after Flatten the positions are gone.
3. *Why global-average-pool the gradients?* — It gives one importance weight per feature map; the map itself then supplies the "where".
4. *Why the ReLU at the end?* — We only want regions that support the class; negative values support the other class.
5. *Why the logit and not the probability?* — Section 3: saturation.
6. *Why are the maps so blurry?* — Section 6: 13×13 resolution.
7. *How do you know your hand-written version is correct?* — `test_matches_direct_autograd` recomputes it with `torch.autograd.grad` and matches to 1e-5; hooks are removed after use.
8. *Does Grad-CAM prove what the network "looks at"?* — No: it shows correlation with the class score at a coarse resolution; it is a diagnostic, not a proof. We say so in the findings.
9. *Why validation images and not test?* — Test is untouched until Stage 8A; Grad-CAM on test happens there (Hana's 8A outputs).
10. *Why not just `F.interpolate(..., mode="bilinear")`?* — It spreads the 13 cells evenly over 32 pixels (cell 0 at pixel ≈ 0.7, cell 12 at ≈ 30.3), but their receptive fields are centred at 3.5 … 27.5, so the overlay would be stretched ~3 px outward per side (~10% of the image) and border evidence would look more "on the border" than it is. Found in Hana's P3-1 review; fixed before 8A. How the centre is found: follow (start, jump) through the layers: a valid 3×3 conv adds 1·jump to start, a 2×2 pool adds 0.5·jump and doubles jump → conv1 (1, 1), pool1 (1.5, 2), conv2 (3.5, 2). Tested in `tests/test_gradcam_geometry.py`.
