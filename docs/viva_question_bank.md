# Viva question bank (Stage 12.2 / 12.3)

Five "what happens if…" questions for each of the six components, then ten general design questions.
Each question has a one-minute answer, the one-line code change an examiner might ask for, and what the output becomes.

**How to read the "Effect" lines.** Every effect is labelled:
- **MEASURED**: we ran it; the number comes from a file in `results/` (named).
- **FROM THE CODE**: certain from reading the code (shapes, errors, what gets saved); no run needed.
- **EXPECTED (not run)**: our reasoned prediction. Say "we did not run this; we expect…" in the viva. Never present an
  expected effect as a result.

Numbers: test = official Stage 8A test set (20,000 images, evaluated once); val = validation (10,000 images).

**Who answers what (12.2 / 12.3).** Hana wrote components 1, 2, 3 and 6 (and 8A, 8B, the bonuses, the demo).
Habiba wrote components 4 and 5 (5B CNN, Stage 7 Grad-CAM, 6.6).
- 12.2: Hana answers three questions from 1, 2, 3 or 6; Habiba answers three from 4 or 5.
- 12.3: Hana answers two from 4 or 5; Habiba answers two from 1, 3 or 6.
Record the drill in `docs/stage12_viva_notes.md` (section 3).

---

## 1. FFT and radial spectrum (`src/features/fft.py`) — owner Hana

**1.1 What happens if we remove `fftshift`?**
*Change:* `F = np.fft.fft2(gray)` (instead of `np.fft.fftshift(np.fft.fft2(gray))`).
*Answer:* `fft2` puts the zero frequency (DC, the mean brightness) in the corner (0, 0). `fftshift` moves it to the
centre (16, 16), so the distance from the centre equals the frequency. `radial_profile` measures distance from (16, 16).
Without the shift, (16, 16) holds the highest diagonal frequency, so "ring 0" becomes the highest frequency, the rings
run roughly backwards, and DC and the lowest frequencies end up in the corners beyond radius 16, where they are dropped.
*Effect (FROM THE CODE):* the 16 numbers no longer mean "low to high frequency"; Figure `fig_radial.png` and the
Cohen's d per ring lose their meaning. *(EXPECTED, not run):* the SVM may still learn something, because standardised
features in any order still carry information, but the lowest frequencies are lost.

**1.2 What happens if we remove the logarithm?**
*Change:* `return np.abs(F)` (instead of `np.log1p(np.abs(F))`).
*Answer:* magnitudes span several orders of magnitude; the DC term alone is about the sum of all pixels (around 460 for
a mid-grey 32 × 32 image in [0, 1]), high frequencies are tiny. The log compresses that range so every ring is visible,
and it turns multiplicative differences into additive ones, which suits the Euclidean distance of the RBF kernel.
*Effect (EXPECTED, not run):* the StandardScaler rescales each ring, so the SVM is not completely broken, but each
ring's distribution becomes heavily skewed and a few bright images dominate; we expect lower accuracy. The radial plot
would show one spike at ring 0 and nothing else.

**1.3 What happens if we keep the corner frequencies (radius 16 to 22)?**
*Change:* `N_BINS = 23`.
*Answer:* a 32 × 32 image has frequencies up to 16 cycles per image per axis. Rings with r ≥ 16 exist only in the four
corners (diagonal frequencies), so they are not full circles. We left them out so every bin is a complete ring.
Stage 4 showed that the class difference grows towards high frequencies (Cohen's d from about 0 at ring 2 to +0.95 at
ring 15), so the corners might carry signal. The report lists this as a limitation (Nyquist ring 16 excluded).
*Effect (FROM THE CODE):* 30 features instead of 23, so `FEATURE_NAMES`, the caches and the saved SVM must all be
rebuilt. *(EXPECTED, not run):* a small gain at most; a possible ablation, not done.

**1.4 What happens if we compute the FFT on colour instead of grey?**
*Change:* `preprocess(img, grayscale=False)` and one radial profile per channel (48 FFT features).
*Answer:* decision D2 was grayscale. CIFAKE files are JPEG with 4:2:0 chroma subsampling (Stage 1.5): colour is stored
at half resolution, so the high-frequency colour detail is already removed in both classes. The detail that separates
real from fake is in the brightness (luma) channel.
*Effect (EXPECTED, not run):* three times the cost for little gain; the extra colour rings would mostly repeat
low-frequency content.

**1.5 What happens if we multiply the image by a window before the FFT?**
*Change:* `gray = gray * np.outer(np.hanning(32), np.hanning(32))` at the start of `log_spectrum`.
*Answer:* the FFT treats the image as periodic. The jump between the left and right edges (and between top and bottom)
becomes fake energy along the two axes of the spectrum (spectral leakage, a bright cross). We used no window
(a caveat in the report, from Habiba's review). Stage 4 found the extra FAKE energy concentrated near the vertical axis
(u = 0). A window would tell us how much of that is real image content and how much is border leakage.
*Effect (EXPECTED, not run):* the cross along the axes weakens; low-frequency rings change most. This is the cleanest
follow-up experiment for the anisotropy finding.

---

## 2. Noise residual and GLCM (`src/features/residual.py`, `texture.py`) — owner Hana

**2.1 What happens if the median filter is 5 × 5 instead of 3 × 3?**
*Change:* `median_filter(gray, size=5, mode="reflect")`.
*Answer:* the residual is "image minus smoothed image". A larger filter removes more, so the residual contains real
image structure (texture and small edges up to about 2 pixels), not only pixel-level noise. In a 32 × 32 image, a 5 × 5
window is a large part of the object.
*Effect (EXPECTED, not run):* residual variance rises in both classes and depends more on content (which object), so the
class separation of the residual group (78.42% val alone, `feature_ablation.csv`) should weaken.

**2.2 What happens if we use a Gaussian blur instead of the median?**
*Change:* `gray - cv2.GaussianBlur(gray, (3, 3), 0)`.
*Answer:* the median keeps edges sharp, so a clean edge leaves almost nothing in the residual. A Gaussian blurs edges,
so every edge leaves a strong line in the residual. The residual then measures "how many edges" rather than "what is
the noise like".
*Effect (EXPECTED, not run):* residual statistics become more content-driven; kurtosis especially changes, because
edges create heavy tails.

**2.3 What happens if GLCM uses 256 grey levels instead of 32?**
*Change:* `LEVELS = 256`.
*Answer:* the GLCM has LEVELS × LEVELS cells. A 32 × 32 image gives only about 992 neighbour pairs per direction. 256
levels means 65,536 cells for about 1,000 pairs: almost every cell is empty, and the statistics become noisy. Contrast
also scales with the square of the level range (roughly 64 times larger), although the StandardScaler removes that.
*Effect (EXPECTED, not run):* noisier texture features and a lower GLCM-only accuracy (80.01% val with 32 levels).

**2.4 What happens if GLCM uses only the horizontal direction?**
*Change:* `ANGLES = [0]`.
*Answer:* angle 0 pairs each pixel with its right neighbour (horizontal detail). Stage 4 found that the extra FAKE energy
is strongest at high vertical frequencies, i.e. differences from one row to the next, which the vertical neighbour pair
(angle π/2) sees. Averaging over four angles also makes the features independent of object orientation.
*Effect (EXPECTED, not run):* GLCM loses some of its strongest evidence; we expect a lower GLCM-only accuracy. Using
angle π/2 alone might lose less than angle 0 alone.

**2.5 What happens if the neighbour distance is 2 pixels instead of 1?**
*Change:* `distances=[2]` in `graycomatrix`.
*Answer:* distance 1 compares neighbouring pixels, which is exactly the highest frequency. On the training set the mean
GLCM contrast is 17.2 for FAKE vs 12.5 for REAL (Stage 3), i.e. fakes have more pixel-to-pixel variation. Distance 2
measures texture at a coarser scale, closer to the object content.
*Effect (EXPECTED, not run):* weaker class separation, because the class difference lives at the finest scale.

---

## 3. SVM (`src/models/classical.py`) — owner Hana

**3.1 What happens if we remove the StandardScaler?**
*Change:* `Pipeline([("svc", SVC(kernel="rbf", C=C, gamma=gamma, ...))])`.
*Answer:* the RBF kernel uses Euclidean distance. The 23 features have very different ranges: GLCM contrast around 15,
FFT log energies around 0.5, residual variance around 0.003. Without scaling, GLCM contrast alone decides every
distance, and the residual features are effectively ignored. Also, gamma = 0.01 was tuned for standardised features.
*Effect (EXPECTED, not run):* a large drop, probably towards or below the GLCM-only result.

**3.2 What happens if we use gamma = 'scale' instead of the tuned 0.01?**
*Change:* `make_svm(C, "scale")`.
*Answer:* 'scale' is 1 / (number of features × variance) ≈ 1/23 ≈ 0.043 after standardisation: each training point's
influence reaches less far, so the boundary is more wiggly.
*Effect (MEASURED, `feature_ablation.csv` row `all` vs `val_results.csv`):* 88.38% val accuracy with gamma = 'scale'
vs 89.67% with the tuned 0.01, both with C = 100: tuning gamma is worth 1.29 points.

**3.3 What happens if C is 1,000 instead of 100?**
*Change:* `SVM_C_GRID = [1.0, 10.0, 100.0, 1000.0]`.
*Answer:* C punishes training errors. Larger C = harder margin, fits the training points more closely, more risk of
overfitting, slower training. Our best C (100) is at the edge of the grid. The grid showed a plateau (small changes
between C = 10 and 100), so we did not extend it, and we say so.
*Effect (EXPECTED, not run):* about the same validation accuracy, longer training. An honest answer: "the grid edge is a
limitation; the plateau makes a large gain unlikely".

**3.4 What happens if we train on all 90,000 images instead of 20,000?**
*Change:* `SUBSAMPLE_N = 90_000` in `src/models/common.py`.
*Answer:* kernel SVM training time grows roughly with the square of the number of samples (or worse), so 4.5 times more
data means roughly 20 times longer. That is why decision D3 fixed a 20k stratified subsample (seed 42). The baseline uses
the same 20k, so the comparison is fair.
*Effect (EXPECTED, not run):* a small accuracy gain (the SVM already reaches 91.05% on its training subsample vs 89.67%
on val, so it is not starved of data); training would take hours.

**3.5 What happens if the final SVM is trained without `probability=True`?**
*Change:* `make_svm(C, gamma, probability=False)` in the final refit.
*Answer:* every model must output P(fake) so the same threshold (0.5), ROC-AUC and the demo work the same way. The SVM's
probabilities come from Platt scaling: a sigmoid fitted on the decision values.
*Effect (FROM THE CODE):* `SVMDetector.__init__` raises `ValueError("the SVM must be fitted with probability=True")`, so
the robustness runner, the 8A test run and the demo refuse to start.

---

## 4. The CIFAKE CNN (`src/models/cnn.py`, `src/train.py`) — owner Habiba

**4.1 What happens if we use padding 'same' instead of 'valid'?**
*Change:* `nn.Conv2d(channels, f, KERNEL_SIZE, stride=1, padding=1)`.
*Answer:* the paper says stride 1 and no padding. With padding 1, the shapes become 32 → 32 → 16 → 16 → 8, so the flatten
gives 128 × 8 × 8 = 8,192 values instead of 128 × 6 × 6 = 4,608.
*Effect (FROM THE CODE):* 159,361 parameters instead of 155,777 (the dense layer grows from 4,609 to 8,193 weights);
the Grad-CAM map becomes 16 × 16 instead of 13 × 13, and the cell-centre geometry in `src/explain/geometry.py` would
have to change. *(EXPECTED, not run):* accuracy about the same; it is no longer the paper's network.

**4.2 What happens if the demo forgets to divide by 255?**
*Change:* in `to_input`: `return batch.permute(0, 3, 1, 2).float()`.
*Answer:* the network was trained on pixel values 0 to 1 (Keras `Rescaling(1/255)`). Feeding 0 to 255 multiplies the
first layer's input by 255, the activations explode, and the logit becomes huge.
*Effect (EXPECTED, not run):* almost every image gets P(fake) ≈ 0 or 1 with full confidence, mostly one class. This is
why there is exactly ONE function `to_input` used by training, validation, the detector, Grad-CAM and the demo.

**4.3 What happens if we use PyTorch's default initialisation instead of Glorot?**
*Change:* delete the line `keras_init(self)`.
*Answer:* the paper used Keras, whose default is Glorot-uniform weights and zero biases. PyTorch's default is
Kaiming-uniform with non-zero biases. We copied the Keras defaults to reproduce the paper as closely as possible.
*Effect (EXPECTED, not run):* a different starting point; accuracy probably within the seed-to-seed spread
(± 0.19 on val), but the reproduction would be less faithful.

**4.4 What happens if we turn off early stopping?**
*Change:* `PATIENCE = 50` in `src/train.py` (so it runs all 50 epochs).
*Answer:* the validation loss stops improving after a few epochs and then rises (overfitting). But `train_one_seed`
saves the weights ONLY when the validation loss improves (like Keras `restore_best_weights=True`).
*Effect (FROM THE CODE):* the saved model is still the best epoch, so the reported accuracy would be the same; only the
training time grows and `cnn_history.csv` shows the rising validation loss. If you also deleted the "save only when
improved" line, the last-epoch model would be overfitted (EXPECTED, not run).

**4.5 What happens if we train five seeds instead of three?**
*Change:* `SEEDS = (0, 1, 2, 3, 4)`.
*Answer:* different seeds give different initial weights and batch orders. The spread is small on clean images (test
93.47 ± 0.06) but large under JPEG Q50 (seed drops 4.03 / 6.16 / 4.98, std 1.07). Our hypothesis margin (+0.61 points)
is smaller than that spread, which is why we call the support weak.
*Effect (EXPECTED, not run):* a better estimate of the CNN's mean drop and its spread; the verdict could go either way
because the margin is within one standard deviation. (Any new seed would need the test set, which is locked, so this
would be validation-only.)

---

## 5. Grad-CAM (`src/explain/gradcam.py`) — owner Habiba

**5.1 What happens if we take the gradient of the probability instead of the logit?**
*Change:* `score = torch.sigmoid(sign * z)`.
*Answer:* d sigmoid(s)/ds = p(1 − p), a single number per image. It multiplies every alpha_k by the same positive factor.
Because each map is divided by its own maximum, the SHAPE of the map stays the same for most images. But for very
confident images p(1 − p) becomes tiny, and in float32 it becomes exactly 0 once p rounds to 1 (|z| above about 17).
*Effect (FROM THE CODE):* identical normalised maps for moderately confident images; empty maps for the most confident
ones. The logit avoids this, which is why Grad-CAM uses the class score before the softmax/sigmoid.

**5.2 What happens if we remove the ReLU on the CAM?**
*Change:* `cam = (alpha * A).sum(dim=1, keepdim=True)`.
*Answer:* positive values = regions that push the score UP for the chosen class; negative values = regions that are
evidence for the other class. The ReLU keeps only the first kind, which is what "why did it choose this class" means.
*Effect (FROM THE CODE):* the maps contain negative values; our plots use vmin = 0, so negative regions are clipped to
the darkest colour, and the centre-share statistic (which assumes non-negative mass) is no longer meaningful.

**5.3 What happens if we hook the first convolution instead of the last?**
*Change:* `GradCAM(model, layer=model.features[1])`.
*Answer:* the first layer's maps are 30 × 30 (higher resolution) but they respond to low-level patterns (edges, colour),
not to what the network finally uses for its decision. Grad-CAM uses the last conv layer as the best balance of
resolution and meaning.
*Effect (FROM THE CODE):* with `upsample=True` it crashes: the resize matrix is built for 13 cells and the map has 30.
With `upsample=False` it returns 30 × 30 maps.

**5.4 What happens if we use plain bilinear resizing (F.interpolate) instead of our geometry?**
*Change:* `cam = F.interpolate(cam[:, None], size=(32, 32), mode="bilinear", align_corners=False)[:, 0]`.
*Answer:* a 13 × 13 map cell j corresponds to input pixel 2j + 3.5 (the centre of its receptive field). Plain bilinear
resizing spreads the 13 cells evenly over 0–31, stretching the map about 3 pixels outward on each side, so evidence
appears closer to the border than it is. This was the P3-1 review fix.
*Effect (MEASURED, P3-1 re-run, `gradcam_stats.csv`):* with our geometry the FAKE centre share is 0.304 (was 0.274 with
bilinear); REAL is 0.256. The 13 × 13 statistics are unchanged, because the fix only affects the upsampling.

**5.5 What happens if we explain the TRUE class instead of the PREDICTED class?**
*Change:* `cams, logits = gc.maps(images, target="true", labels=labels)`.
*Answer:* for a correct image both are the same. For a misclassified image, "predicted" shows what misled the network;
"true" shows the (weak) evidence for the right answer. We use "predicted" for the image grid and "true" for the
per-class means.
*Effect (MEASURED, `gradcam_stats.csv`):* over all 10,000 val images the centre share barely changes: REAL 0.256 (true)
vs 0.257 (predicted), FAKE 0.304 vs 0.306, because about 94% of images are classified correctly.

---

## 6. JPEG robustness (`src/attacks.py`, `src/eval/robustness.py`) — owner Hana

**6.1 Why do Q95 and Q90 change almost nothing?**
*Change (to show it):* print PSNR of Q75 vs Q90 re-encoding (`psnr(clean, jpeg(clean, 75))`).
*Answer:* every CIFAKE file is already JPEG quality 75 (all 200 sampled files, Stage 1.5). Re-encoding at a higher
quality cannot remove detail that is already gone, and re-encoding at the same quality is almost idempotent.
*Effect (MEASURED, Stage 6):* Q75 re-encoding has PSNR 47 dB, higher than Q90's 41 dB; test accuracy at Q95/Q90/Q75 is
within 0.4 points of clean for both models. Q50 is the first level harsher than the original: SVM 89.42 → 83.76.

**6.2 What happens if we add quality 30?**
*Change:* `for q in (100, 95, 90, 75, 50, 30):` in `all_attacks()`.
*Answer:* stronger quantisation removes more high frequencies and adds 8 × 8 block edges. Both models rely on
high-frequency evidence.
*Effect (EXPECTED, not run on the dataset):* a larger drop for both. In the demo (one example, not a measurement) the B1
slider turned a fake "dog" into "Real" at Q40. The test set is locked, so this could only be a validation experiment.

**6.3 What happens if the SVM reused the cached clean features under attack?**
*Change:* in `SVMDetector.predict_proba`, look up the cached features instead of `images_to_features(images)`.
*Answer:* the attack changes the pixels; the features must be recomputed from the degraded pixels, otherwise the model
never sees the attack.
*Effect (FROM THE CODE):* the SVM's accuracy would be identical under every attack: a meaningless "perfectly robust"
result. Our detectors always recompute from pixels, and the runner's sanity check confirms clean = `val_results.csv`.

**6.4 What happens if we use 4:4:4 chroma (no colour subsampling)?**
*Change:* `subsampling=0` in `jpeg()`.
*Answer:* 4:2:0 stores colour at half resolution, matching how the CIFAKE files were saved. With 4:4:4, colour is kept
at full resolution, so the RGB PSNR rises; brightness (luma) is almost unchanged.
*Effect (EXPECTED, not run):* the SVM (grey features only) barely changes; the CNN (RGB input) might change slightly.
We kept 4:2:0 because it matches the data and common practice.

**6.5 Why does the SVM collapse under resize and blur but not under JPEG Q75?**
*Change (milder resize):* `for s in (0.9, 0.75, 0.5):`.
*Answer:* resize and blur are low-pass filters: they remove exactly the high-frequency rings where fakes have more energy
(Cohen's d up to +0.95 at ring 15). After them, a fake looks like a real image, so the model calls almost everything
REAL. JPEG Q75 keeps most of that band.
*Effect (MEASURED, test):* SVM 89.42 → 52.81 (resize × 0.75), 50.66 (× 0.5), 50.68 (blur σ 1); on validation its
FAKE recall falls to 0.03–0.26. *(EXPECTED, not run):* × 0.9 would hurt less. B4 (training with random JPEG) also made
the CNN 3.8–5.5 points better under resize and blur on validation (MEASURED, B4).

---

## 7. General design questions

**G1. Why reproduce a 32 × 32 dataset when real photos are much larger?**
CIFAKE is the paper's dataset; a reproduction must use the same data to be comparable (93.47% vs 92.98%). The cost is
that conclusions hold only for small images; the demo and B3 show this limit. Testing at full resolution is future work.

**G2. Why split validation from the training set, and why use the test set only once?**
All tuning (C, gamma, epochs, thresholds, decision rules) used validation. If we had looked at test results while
choosing, the test score would be optimistic. 8A ran once on a frozen commit (bb0c2e8), wrote `TEST_RUN.lock` and hashes;
everything later only reads those files.

**G3. Why add an SVM on hand-crafted features when the CNN is better?**
The SVM is interpretable: each feature has a DIP meaning (frequency ring, noise, texture), so it tells us WHAT differs
between real and fake. It also tests our hypothesis: does a detector built on high-frequency cues break more under
compression? The CNN is the paper's model; the SVM is our extension.

**G4. Why a logistic-regression baseline on raw pixels?**
To show how much is solvable without any image processing: 67.42% test. The SVM (89.42%) and the CNN (93.47%) must
beat it, otherwise the features or the network add nothing.

**G5. Why report more than accuracy?**
The classes are balanced, so accuracy is meaningful, but it hides the direction of errors. Precision, recall and the
confusion matrix showed that resize/blur make the models call fakes REAL, while JPEG Q50 makes them call reals FAKE
(Stage 8B). ROC-AUC measures ranking independent of the 0.5 threshold.

**G6. Is the hypothesis really supported?**
By our pre-registered rule, yes: the SVM loses 5.67 points at Q50 vs the CNN's 5.06 ± 1.07 (margin +0.61; paired
bootstrap 95% CI [+0.06, +1.13], 1.2% of resamples ≤ 0). But the margin is smaller than the CNN's seed-to-seed spread, and
one of three seeds lost more than the SVM. So we call it weak support, and we did not change the rule after seeing it.

**G7. What did the bonuses add?**
B4: training with random JPEG cut the CNN's Q50 drop from 5.26 to 1.11 points on validation, at a cost of 0.64 clean
points. B3: on other generators the models fail (CNN about 50%) except SD 1.5 and Wukong (AUC 0.76–0.82), so they learned
a Stable-Diffusion-family fingerprint, not "AI in general". B5: adding the FFT as a fourth CNN channel did not help
(92.73 vs 93.85 clean).

**G8. Is the project reproducible?**
Stage 10A re-ran everything from a clean clone. Data, splits, features and the final SVM reproduce exactly; the 8A test
files pass their hash check. The GPU-trained CNN is not bit-exact (93.81 ± 0.31 vs 93.85 ± 0.19 on validation), so the
strict verdict is NOT REPRODUCED, but every conclusion holds under the rules fixed in advance. We report it as it is.

**G9. What is the biggest weakness, and what would you do next?**
The detectors learn one generator at one tiny resolution and fail under resizing and blur. Next: train on several
generators (GenImage), test at full resolution, and use augmentation with resize/blur as B4 did with JPEG.

**G10. What did the AI assistant do, and what did you do?**
We declare it in the report (D24): the assistant helped write code, documents and reviews. We ran every experiment
ourselves in Colab, checked every output before committing, made the design decisions (D1–D29, HYPOTHESIS.md) and can
explain each line; every number in the report is generated from our own result files.
