# Pre-registration (written before any model result exists)

The value of this file is its git commit date: it proves the question, the
prediction and the metrics were fixed before we saw any number.
Do not edit after the first model result; if something must change, add a dated
"Amendment" section below and say why.

## Research question
Does a frequency-feature detector (SVM on FFT spectrum, noise-residual and GLCM
features) stay more accurate than the CIFAKE CNN (Bird & Lotfi, IEEE Access 2024)
as JPEG quality drops from 95 to 50?

## Prediction
No. We predict the frequency-feature SVM loses accuracy faster than the CNN as
JPEG quality drops, because JPEG quantisation removes high-frequency DCT
coefficients, which is where the spectral differences between real and generated
images are expected to sit. The CNN can also use colour and content cues that
survive compression.

Known data property (Stage 1, not a model result): every CIFAKE file is already
JPEG quality 75 with 4:2:0 subsampling in both classes. We therefore expect little
change at quality 95 and 90, and the first clear drop at quality 50.

The prediction is falsified if the SVM's accuracy drop from clean to quality 50 is
smaller than or equal to the CNN's drop (CNN = mean over its 3 seeds). We also report
which model is more accurate at each quality level, since that is the research
question's "stays more accurate".


## Data and splits
- CIFAKE (Kaggle `birdy654/cifake-real-and-ai-generated-synthetic-images`), 32x32 RGB.
- Train 90,000 / validation 10,000: stratified 90/10 split of CIFAKE train, seed 42
  (`src/split.py`); test = CIFAKE's own 20,000 images.
- Frozen in `data/splits/{train,val,test}.idx`; SHA-256 hashes in README.md.
- All tuning, model and seed selection, thresholds and ablations use validation only.
  The test set is used once, in Stage 8A.

## Metrics
- Clean test set: accuracy, precision, recall, F1 (positive class = FAKE, label 1), ROC-AUC.
- Robustness: accuracy vs JPEG quality 95, 90, 75, 50 (plus 100 as a sanity check
  that should match clean accuracy), one curve per model. Resize, blur and noise
  as secondary degradations.
- CNN reported as mean ± std over 3 training seeds (D10).
- Reproduction target: the paper's 92.98%. Mean within 3 percentage points
  (>= 89.98%) = reproduced; 3-6 points below = partially reproduced, gap explained;
  more than 6 points below = re-check settings before the freeze (D9).

## Models compared
1. Baseline: logistic regression on raw pixels.
2. Classical DIP: RBF-SVM on FFT radial spectrum + noise residual + GLCM features
   (trained on a fixed-seed 20k stratified subsample, D3).
3. CIFAKE CNN, reproduced.
