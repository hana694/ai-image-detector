# Stage 6.6 — The CNN in the robustness runner: what changed and how to defend it

## What changed (and what did not)
- `src/eval/robustness.py` → `main()`: **one line**, the change agreed in Handoff 1:
  `detectors = list(load_detectors(weights_dir)) + [load_cnn_detector(weights_dir, RESULTS)]`.
  The reference CNN (seed 0, D10) is loaded from Drive with its SHA-256 checked and named `cnn_reference`, which gives it the green triangle in the figures (`MODEL_STYLE`) and the `\RN{...@cnn@...}` report keys.
- `seed_drops_main()` + `hypothesis_preview()` at the end of the same file, **agreed with Hana in P2-1 Q8**: all 3 CNN seeds go through the same runner and attacks into a separate file `results/val_robustness_cnn_seeds.csv`, because HYPOTHESIS.md defines the CNN's drop as the **mean over its 3 seeds**. Run with `python -m src.eval.robustness --cnn-seeds`.
- Not changed: the attacks, `run_robustness`, the Detector interface, the metrics, the sanity checks, the figures code, the splits.
- `tests/test_stage6_6.py` — 2 tests: CNN detectors go through the runner; the hypothesis rule (falsified when SVM drop ≤ CNN mean drop, equality included).
- Notebooks: the 6.6 runs are in `06_robustness.ipynb`; in `full_project.ipynb` Stage 5B now comes **before** Stage 6, because the runner needs the trained CNN.

## 1. Why every detector gets the degraded pixels
The runner degrades the raw validation images once per attack and passes only pixels. `CNNDetector.predict_proba` normalises them exactly as in training (÷255) and runs the network; the SVM recomputes its 23 features. So a JPEG-compressed image is judged on its JPEG-compressed content by every model — no cached clean input can leak in (the guide's main risk for Stage 6).

## 2. The two sanity lines (6.3), now for 3 models
- **Clean = Stage 5A/5B exactly:** the clean CNN row must equal the `cnn_reference` row written in 5B.4 (0.9394). It does because both use the same file, the same `CNNDetector` path, `eval()`, `no_grad()` and the same batch size (1,000). (The printed text says "Stage 5A" for every model; it is Hana's message, the CNN value comes from 5B.)
- **JPEG Q100 within 1 point of clean:** a near-lossless re-encode must not change the decision. Our clean images are already JPEG Q75 (Stage 1.5), so Q100 mostly changes colour via 4:2:0 subsampling.
- The seed file has its own check: each seed's clean accuracy = its row in `cnn_val.csv`.

## 3. The hypothesis (validation preview)
HYPOTHESIS.md: the SVM is predicted to lose accuracy **faster** than the CNN as JPEG quality drops; falsified if the SVM's clean→Q50 drop is smaller than or equal to the CNN's mean drop over 3 seeds. Stage 6 measured the SVM's drop: 5.83 points. 6.6 measures the CNN's. This is a **preview on validation**; the official answer is the single Stage 8A test run. Why Q50: the images are already Q75, so Q95–Q75 re-encodes change almost nothing; Q50 is the first level harsher than the original compression.

## 4. Our actual results (run on 2026-12-13, Colab T4, 10,000 validation images)
Sanity: clean = Stage 5A/5B exactly for all 3 models (0.6725 / 0.8967 / 0.9394); JPEG Q100 vs clean |diff| 0.0024 / 0.0006 / 0.0013 (all OK); each seed's clean accuracy = its `cnn_val.csv` row.

| Attack | Baseline | SVM | CNN reference | CNN seed 0 / 1 / 2 |
|---|---|---|---|---|
| clean | 67.25 | 89.67 | 93.94 | 93.94 / 93.97 / 93.63 |
| JPEG Q100 | 67.01 | 89.73 | 93.81 | 93.81 / 93.97 / 93.46 |
| JPEG Q95 | 67.58 | 89.62 | 93.76 | 93.76 / 93.97 / 93.42 |
| JPEG Q90 | 67.36 | 89.36 | 93.75 | 93.75 / 93.86 / 93.43 |
| JPEG Q75 | 67.31 | 89.76 | 93.86 | 93.86 / 93.93 / 93.57 |
| JPEG Q50 | 65.58 | 83.84 | 89.48 | 89.48 / 87.63 / 88.64 |
| resize x0.75 | 63.19 | 52.85 | 67.34 | 67.34 / 68.86 / 65.22 |
| resize x0.5 | 62.96 | 50.72 | 63.23 | 63.23 / 64.81 / 61.22 |
| blur 0.5 | 66.62 | 62.73 | 77.58 | 77.58 / 80.03 / 75.76 |
| blur 1.0 | 62.72 | 50.83 | 63.32 | 63.32 / 64.58 / 60.99 |
| noise 2 | 63.69 | 89.57 | 93.67 | 93.67 / 93.90 / 93.39 |
| noise 5 | 58.71 | 88.40 | 93.18 | 93.18 / 93.77 / 92.97 |

- **Hypothesis preview (validation):** clean→Q50 drop SVM **5.83** points vs CNN **5.26 ± 0.97** points (seeds: 4.46 / 6.34 / 4.99) → by the pre-registered rule the prediction is **supported** (5.83 > 5.26). **But the margin (0.57 points) is smaller than the seed-to-seed spread (std 0.97) and one seed (6.34) drops more than the SVM**, so on validation the two models lose a similar amount under JPEG Q50; the evidence for "the SVM loses faster" is weak. The official answer is the 8A test run. In relative terms: SVM loses 6.5% of its clean accuracy, CNN 5.6%.
- **JPEG ≥ Q75 changes nothing for any model** (|diff| ≤ 0.4 points): the images are already Q75. Q50 is the first harsher level and costs all models (baseline only 1.67 points, it never used the fine detail).
- **Low-pass attacks hurt both learned models most.** The CNN stays above chance where the SVM falls to chance (resize ×0.5: 63.2% vs 50.7%; blur σ 1: 63.3% vs 50.8%), but the CNN also loses 27–31 points: both rely mostly on fine, high-frequency detail (Stage 4), which resizing and blurring remove.
- **Noise:** CNN −0.76 points at σ 5, SVM −1.27, baseline −8.54.
- At every attack the CNN is the most accurate of the three models.

## Likely viva questions
1. *What did you change in Hana's runner?* — One line in `main()` (agreed) and a separate seed entry point (agreed in Q8); nothing in the attacks, interface or metrics.
2. *Why a separate file for the seeds?* — So `val_robustness.csv` and the 4 figures stay as agreed (3 models), while the hypothesis still uses the 3-seed mean it pre-registered.
3. *Why is the clean CNN number exactly the 5B number?* — Same checkpoint, same detector code, deterministic inference, fixed batch size.
4. *Does a validation result answer the hypothesis?* — No, it previews it; the test run in 8A answers it.
5. *Why does resize/blur hurt so much?* — Both are low-pass filters: they remove the high-frequency detail where real and fake differ most (Stage 4).
