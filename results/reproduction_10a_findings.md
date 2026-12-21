# Stage 10A — what the clean-clone reproduction shows

Hand-written reading of `results/reproduction_10a.md`. Every number below comes from the archived regenerated files in `results/repro_10a/`, compared with the committed results.

**Run.** Hana ran `reproduce.sh` from commit `ada9344` on a Colab T4 on 2026-12-20/21. The whole pipeline from Stage 1 to the report numbers took about 85 minutes. Two of my own bugs in the reproduction script were then fixed in commit `69956a3`:
- timing columns were being judged as results;
- Stage 8B did not draw `fig_category_check.png`.

After the fix, the comparison was redone and Stage 8B was rerun on the same runtime (`--compare-only --rerun stage8b`).

**Strict verdict: NOT REPRODUCED.** The file counts are 27 EXACT, 4 CLOSE, 24 DIFFERENT, 0 MISSING, 10 REDRAWN, 13 INPUT and 6 PROSE. We keep the strict rule that was written before the run, and we do not loosen it after seeing the result.

## What was reproduced exactly
- **Data and splits.** The CIFAKE zip matches the Stage 1 SHA-256, and all three split files match the frozen hashes.
- **Locked test results.** All 11 Stage 8A outputs pass their hash check. `tables.md` and the 4 test figures were rebuilt from the saved test files, and the 4 figures are byte-identical. The test set was not evaluated again.
- **Stage 1, 3 and 4 outputs.** The data statistics, format check, both mean spectra and both radial profiles are pixel-identical (all spectrum and radial figures for images and residuals). `frequency_stats.csv` is CLOSE, with a largest difference of 7×10⁻⁷, which is float rounding.
- **SVM.** The 20k training subsample is bit-identical. The final SVM (C=100, γ=0.01) scores 89.67% on validation in both runs, with identical precision, recall and AUC. Under the 12 attacks it differs by at most 1 image out of 10,000, at Q100, blur σ1 and noise σ2. The B4 SVM rows and the B3 SVM rows are identical.
- **Stage 8B error analysis.** The analysis tables and all 8 figures are identical. In `errors.md`, two lines differ: line 3 differs only by a trailing space, and the "fft_only" ablation accuracy is 78.52 instead of 78.51.

## What differs, and why
1. **The CNN (Stage 5B), and everything built on it.** Retraining with the same seeds, the same initial weights and the same batch order gave different weights:
   - seeds 0, 1 and 2 reached 93.72 / 94.16 / 93.56% (mean 93.81 ± 0.31);
   - the original run had 93.94 / 93.97 / 93.63% (mean 93.85 ± 0.19);
   - the best epochs also changed.

   The most likely cause is that GPU training is not bit-reproducible. We run `torch.use_deterministic_algorithms(True, warn_only=True)`, which still allows some non-deterministic CUDA kernels, and their summation order changes from run to run. We did not run a separate same-runtime test to prove this.

   The difference carries into every file computed from the CNN. That is 22 of the 24 DIFFERENT files: `cnn_*`, `val_results`, `val_robustness*`, Grad-CAM, the B3/B4/B5 CNN results, and `numbers.tex`/`numbers_list.md`. The 10 REDRAWN figures come from the same source.
2. **Small CPU solver drift.** The pixel baseline (logistic regression, lbfgs) stopped after a different number of iterations (1774 vs 1848 at C=1) and scored 67.35% instead of 67.25% on validation. That is +10 images, and every attack row is within 0.15 points. The SVM grid search is CLOSE, with differences of ≤1 image and support-vector counts ±3. This puts `baseline_grid.csv` in DIFFERENT, because the integer `n_iter` column is judged too. Our guess is that the T4 runtime's CPU or its BLAS thread count differs from the CPU-only runtime used on Dec 13, which changes floating-point summation order. We did not verify this.

## Do the conclusions still hold?
We applied the decision rules that were fixed before the original runs to the regenerated numbers.

| Conclusion | Original | Rerun | Holds? |
|---|---|---|---|
| D9: our CNN matches or beats the paper (92.98%) | val 93.85 ± 0.19 | val 93.81 ± 0.31 | yes |
| Hypothesis (validation): SVM's clean→Q50 drop > CNN's | SVM 5.83 vs CNN 5.26 ± 0.97 | SVM 5.83 vs CNN 5.69 ± 0.73 | yes, but the margin (0.14) is within seed noise |
| B4 improves JPEG robustness (CNN, rule: gap > seed std) | drop 5.26 → 1.11 | drop 5.69 → 1.29 | yes |
| B4 improves JPEG robustness (SVM) | drop 5.83 → 2.33 | 5.83 → 2.33 (identical) | yes |
| B4 clean accuracy cost (CNN) | 93.85 → 93.21 | 93.81 → 93.34 | yes, a small cost |
| B4 side effect: CNN better under resize/blur | +3.8 to +5.5 points | +3.1 to +5.2 points | yes |
| B5 hybrid clean accuracy: worse | 92.73 vs 93.85 | 92.53 vs 93.81 | yes |
| B5 JPEG Q50 drop: within seed noise | 5.23 vs 5.26 | 7.42 ± 2.66 vs 5.69 ± 0.73 | yes, within noise by the rule (gap 1.73 < 2.66), but the hybrid looks less stable |
| Grad-CAM: FAKE maps more centre-weighted than REAL | 0.304 vs 0.256 | 0.323 vs 0.252 | yes |
| B3: only SD 1.5 and Wukong detected (CNN AUC) | 0.79 / 0.82, others ≤ 0.49 | 0.79 / 0.81, others ≤ 0.49 | yes |

The official test-set numbers (Stage 8A) and their hypothesis verdict are locked and were not recomputed. The rerun does not change them.

## Fair summary for the report
The data, the splits, the feature pipeline, the frequency analysis and the final SVM reproduce exactly. The test outputs are verified by hash. The GPU-trained CNN reproduces statistically but not bit-for-bit: 93.81 ± 0.31 vs 93.85 ± 0.19. As a result, every CNN-derived number moves within seed-to-seed variation, and every conclusion stays the same.

One caveat should be stated plainly: the validation hypothesis margin is small in both runs, and the test-set margin is also small (bootstrap CI [+0.06, +1.13]). The hypothesis is "supported, but weakly", not "strongly".
