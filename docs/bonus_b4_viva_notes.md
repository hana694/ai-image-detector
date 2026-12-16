# Bonus B4 — JPEG-augmented training: what the code does and how to defend it

> **Bonus B4 — validation-only experiment.** No B4 number comes from the test set, and B4 results are never mixed with the Stage 8A tables.

## What exists
- `src/bonus/b4_jpeg_aug.py`: trains the B4 models (CNN, 3 seeds, and SVM), runs the Stage 6 robustness runner on validation for the Core and B4 models, and writes `results/bonus_b4/` and Drive `weights/bonus_b4/`.
- `tests/test_b4.py` has 8 tests, which brings the total to 94. They check:
  - the folder guard;
  - the quality range, and that the qualities are deterministic;
  - that the augmentation uses the same code as the Stage 6 attack;
  - that a resumed run equals an uninterrupted one;
  - that the network really trains on the JPEG copies;
  - the shared feature memo;
  - the Core sanity check;
  - the summary and the plot.
- `notebooks/bonus_b4_jpeg_aug.ipynb` and the Bonus B4 section of `full_project.ipynb` (all code inline).

## 1. The question
Stages 6 and 8A showed that both detectors lose accuracy at JPEG Q50. On test, the SVM dropped 5.67 points and the CNN 5.06 ± 1.06 points. Q50 also flips the error direction: real images get called fake. B4 asks a simple question: **if the model sees compressed images during training, does it still fail when the input is compressed?** This is the "we found a problem and tried a fix" part of the project.

## 2. What changes, and what does not (a controlled comparison)
- **CNN.** In every epoch, each training image is re-encoded as JPEG at a random quality from 50 to 100. A new quality is drawn for every image in every epoch, so over about 13 epochs the network sees each image at many qualities.
  - Everything else is identical to Stage 5B: the architecture, Adam with Keras defaults, batch 32, early stopping on validation loss (patience 5), and the seeds 0, 1 and 2.
  - The initial weights are also the same (`set_seed(seed)`), and so is the shuffle order (`epoch_order(n, seed, epoch)`).
  - So **Core seed s and B4 seed s differ only in the augmentation**. That makes it a paired comparison, not two unrelated trainings.
- **SVM.** It uses the same 20k subsample as Stage 5A. Each image is re-encoded once, at a random quality from 50 to 100 (seed 4044). The 23 features are recomputed from the compressed pixels, and the model is refitted with the **frozen** C=100, gamma=0.01 and probability=True.
  - The SVM learns from a fixed table of features, so "a new quality every epoch" does not exist for it. One compressed copy per image is the natural equivalent.
  - The hyper-parameters are not re-tuned, so that any difference comes from the data and not from a new search.
- **The same JPEG code everywhere.** Augmentation calls `src/attacks.jpeg`: Pillow, 4:2:0 chroma subsampling, the same function as the attack. The model is trained on the same kind of damage it is tested with. (Section 7 explains why this flatters B4.)
- **Determinism.** Each quality depends only on (seed, epoch), so a run resumed after a Colab disconnect sees exactly the same compressed images. A test checks this.

## 3. Why quality 50–100, drawn uniformly
The guide fixes the range. It covers every quality we evaluate (95, 90, 75 and 50). Remember the Stage 1.5 finding: all CIFAKE images are already JPEG Q75. Re-encoding at Q75 or higher changes very little; that is why Stage 6 saw Q75 re-encoding reach a higher PSNR than Q90. So in practice the augmentation that matters is the part between 50 and 75. Q100 copies act almost like clean images, so the model still sees near-original data.

## 4. Why model selection still uses the CLEAN validation set
Early stopping looks at the loss on the clean validation images, exactly as the Core does. If we picked the B4 epoch by Q50 validation accuracy, B4 would be tuned on the very condition we then report, which would bias the comparison in its favour. Using the same selection rule for both keeps the comparison fair.

## 5. Why validation only, and what that means
- The test set was used once, in 8A, and is locked. Every bonus is validation-only by rule.
- Consequence: we have looked at the validation set many times (tuning in 5A and 5B, robustness development), so B4's validation numbers are not an unbiased estimate of performance on new data. What stays meaningful is the **comparison**: Core and B4 are scored on the same 10,000 images, with the same attacks and the same metric code. The report must say "validation-only experiment" every time a B4 number appears.

## 6. How we know the comparison is valid (sanity check)
The B4 run re-scores the frozen Core models (SVM and CNN seeds 0–2) through the same runner. Every Core row (4 models × 12 conditions = 48 rows) must equal the accuracy that Stage 6 and 6.6 already stored. If any row differs, the run stops, because that would mean different images, different attack code or a different model. Only then are the B4 rows compared with them.

Efficiency detail: both SVMs use the same 23 features, so `FeatureMemo` computes them once per attack and gives them to both. This roughly halves the slowest part of the run and does not change any number.

## 7. Decision rule (fixed before the run)
- **B4 improves JPEG robustness for a model** if its clean→Q50 accuracy drop is smaller than the Core model's.
- For the CNN, the difference of the 3-seed means must be larger than the seed standard deviation; otherwise we call it "within seed noise".
- The **clean accuracy cost** is reported next to the gain, never hidden. A model that resists Q50 but loses clean accuracy is a trade-off, not a free win.
- **Side effects:** the other attacks (resize, blur, noise) are reported too. JPEG removes high frequencies, so a model trained on JPEG copies may rely less on high-frequency energy. That could change its behaviour under blur and resize, which also remove high frequencies.
- **Honest limitation:** training and testing with the same JPEG implementation is the easiest case for augmentation. A different encoder (other quantisation tables or chroma subsampling) or double compression could give a smaller gain. We do not claim robustness to "JPEG in general".

## Likely viva questions
- *Isn't this just training on the test condition?* We train on the same kind of damage, but at random qualities, on training images, and we evaluate on validation images the model never trained on. Section 7 states the limitation: the same encoder is the easiest case.
- *Why not augment the SVM per epoch too?* An SVM has no epochs. It is fitted once to a fixed feature table, so one compressed copy per image is the equivalent.
- *Could the gain come from a lucky seed?* Three seeds, a paired design (same initial weights and shuffle order as the Core seeds), and the seed std as the noise threshold.
- *Why not report B4 on test?* The test set had one official use (8A), and the rule written before any result says bonuses never touch it.
- *Why is Q100 in the plot?* It is the "re-encode without real loss" control. It should sit on top of clean for every model.

## 8. Our actual results
*(Filled in after the run: Core vs B4 accuracy at each quality, Q50 drop, clean cost, side effects, verdict per the rule in section 7.)*
