# Stage 2 — splits and pre-registration: what the code does and how to defend it

## What exists
- `src/split.py` — makes the split once and freezes it.
- `data/splits/{train,val,test}.idx` — 90,000 / 10,000 / 20,000 images, committed to git.
- `README.md` — SHA-256 of each .idx file.
- `tests/test_split.py` — 8 tests (3 on the algorithm, 5 on the real frozen files).
- `HYPOTHESIS.md` — research question, prediction, falsification rule, metrics; committed before any model result.

## 1. Why three splits
- **Train (90%)** fits model parameters and the feature scaler.
- **Validation (10% of CIFAKE train)** is for every decision: hyper-parameters, early stopping, seed choice, thresholds, ablations, robustness development.
- **Test (CIFAKE's own 20,000)** is touched **once**, in Stage 8A. If we chose anything by looking at test accuracy, the test number would no longer be an unbiased estimate of performance on new data: we would have fitted our *choices* to it. That is called test-set leakage or "overfitting to the test set".

## 2. Stratified split, fixed seed
- Stratified = each class is shuffled and split separately, so train and validation keep the exact 50/50 REAL/FAKE ratio (validation = 5,000 + 5,000). A plain random 10% could be slightly unbalanced by chance, which would shift accuracy and make the two classes' error rates harder to compare.
- `np.random.default_rng(42)`: a dedicated random generator with a fixed seed. Same seed → identical split on every machine and every run (verified: re-running gave byte-identical files). An unseeded shuffle would make the split unreproducible — the guide's "careful of".
- The file list is sorted before splitting, because directory listing order differs between machines; the seed only reproduces the shuffle if the input order is identical.

## 3. Why the .idx files store paths, not numbers
Each line is `train/REAL/1000 (2).jpg<TAB>0`. An integer index ("image #4711") only means something together with a file listing order; if that order ever changed, the same numbers would silently point to different images. A relative path is self-describing, works on any machine (it is relative to the dataset folder), and can be read by eye. The test set's file is a list of names only — no test image is opened.

## 4. Hashes and freezing
- SHA-256 is a fingerprint of a file: changing a single byte changes the hash completely. The hashes in README.md prove later that the split used for every result is the split we froze today.
- `src/split.py` refuses to run again once the files exist, and `test_hashes_match_readme` fails if a file is changed.
- Files are written with `\n` line endings so Windows and Linux give the same hash.

## 5. What the tests prove (tests/test_split.py)
- No image appears in two splits (the guide's 2.4) and no duplicate line inside a split.
- Sizes and balance: 45k/45k, 5k/5k, 10k/10k.
- Train and validation come only from CIFAKE's train folder, test only from its test folder.
- Labels agree with folder names.
- Hashes match README. I checked that these tests really fail when an image is leaked into validation or a line is removed.

## 6. Pre-registration (HYPOTHESIS.md)
- Writing the prediction before seeing results prevents "HARKing" (Hypothesising After the Results are Known): adjusting the story to whatever came out. The git commit date is the evidence.
- The falsification rule compares the **drop** in accuracy from clean to JPEG quality 50 (SVM vs CNN), because the prediction is about *rate* of degradation, not absolute level.
- Any later change goes in a dated "Amendment" section, never by silently editing.

## Likely viva questions
1. *Why not use CIFAKE's test set for tuning, since it's just another sample?* — Every look that influences a decision leaks information; the final number would be optimistically biased.
2. *Why 90/10?* — 10,000 validation images give a standard error of about 0.25 percentage points on an accuracy near 93% (√(0.93·0.07/10000) ≈ 0.0026), small enough to compare models, while keeping 90% for training.
3. *Is there a risk of near-duplicate images between train and test?* — CIFAR-10 is known to contain some near-duplicates between its own train and test sets; we cannot check CIFAKE's test images before 8A without breaking the test rule, so we state it as a limitation.
4. *What if the split had been unlucky?* — The seed is fixed and pre-stated; we never re-draw the split to get a better number.
