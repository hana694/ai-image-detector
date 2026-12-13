"""Stage 5A runner: fit the baseline and the SVM, tune them on validation, run the
feature ablation, write the result tables and save both models to Drive.

Uses TRAIN and VAL only (the cached features of Stage 3 + the images for the baseline).
Writes:
  results/train_subsample_20k.idx   the fixed 20k training images (relpath<TAB>label)
  results/baseline_grid.csv         5A.1 C grid for the baseline
  results/svm_grid.csv              5A.3 C x gamma grid for the SVM
  results/feature_ablation.csv      5A.4 FFT only / residual only / GLCM only / all
  results/val_results.csv           5A.5 both models, shared metrics, val + train subsample
  results/stage5a_models.json       chosen hyper-parameters + SHA-256 of the saved models
  <weights>/baseline_logreg.joblib, <weights>/svm_rbf.joblib, <weights>/SHA256SUMS.txt

Run from the repo root (CPU runtime, roughly 10-25 min, mostly the SVM grid):
    python -m src.models.train
"""
import argparse
import json
from pathlib import Path

import numpy as np
import sklearn

from src.eval.metrics import compute_metrics, write_rows
from src.features.build import FEATURE_NAMES, load_cache
from src.models.baseline import BaselineDetector, pixels_to_vectors, tune_baseline
from src.models.classical import SVMDetector, feature_ablation, make_svm, tune_svm
from src.models.common import (SUBSAMPLE_N, SUBSAMPLE_SEED, load_images, load_model, save_model,
                               stratified_subsample, update_sha256sums)
from src.split import SPLIT_DIR, load_split, read_idx, sha256_file

RESULTS = Path(__file__).resolve().parents[2] / "results"
SHARED_DIR = Path("/content/drive/MyDrive/ai-image-detector-shared")
CACHE_DIR = SHARED_DIR / "cache" / "features"
WEIGHTS_DIR = SHARED_DIR / "weights"
BASELINE_FILE, SVM_FILE = "baseline_logreg.joblib", "svm_rbf.joblib"
MANIFEST = "stage5a_models.json"


def metric_row(model: str, split: str, y, p) -> dict:
    return {"model": model, "split": split, "n": len(y), **compute_metrics(y, p)}


def load_detectors(weights_dir: Path = WEIGHTS_DIR, results_dir: Path = RESULTS):
    """(BaselineDetector, SVMDetector) from Drive, refusing files whose SHA-256 differs
    from the one recorded in results/stage5a_models.json. Stage 6 starts from this."""
    info = json.loads((Path(results_dir) / MANIFEST).read_text())
    base = load_model(Path(weights_dir) / BASELINE_FILE, info["baseline"]["sha256"])
    svm = load_model(Path(weights_dir) / SVM_FILE, info["svm"]["sha256"])
    return BaselineDetector(base), SVMDetector(svm)


def main(cache_dir: Path = CACHE_DIR, weights_dir: Path = WEIGHTS_DIR, root=None):
    RESULTS.mkdir(parents=True, exist_ok=True)
    split_items = (lambda s: load_split(s)) if root is None else (lambda s: load_split(s, root=root))

    # ---- data: cached features (train/val only) + the fixed 20k subsample ----
    Xf_tr, y_tr, names = load_cache("train", cache_dir)
    Xf_va, y_va, _ = load_cache("val", cache_dir)
    assert names == FEATURE_NAMES, "cache was built with different feature names"
    y_tr, y_va = y_tr.astype(int), y_va.astype(int)
    sub = stratified_subsample(y_tr, min(SUBSAMPLE_N, 2 * int(min(np.bincount(y_tr)))))
    rel = read_idx("train")
    (RESULTS / "train_subsample_20k.idx").write_text(
        "".join(f"{rel[i][0]}\t{rel[i][1]}\n" for i in sub), encoding="utf-8")
    Xf_sub, y_sub = Xf_tr[sub], y_tr[sub]
    print(f"train subsample: {len(sub)} images (REAL {int((y_sub == 0).sum())}, FAKE {int((y_sub == 1).sum())}); "
          f"val: {len(y_va)} images")

    # ---- 5A.2-5A.3: SVM grid on validation, then the final model with probabilities ----
    print("SVM grid (C x gamma), scored on validation:")
    grid_rows, (C, gamma) = tune_svm(Xf_sub, y_sub, Xf_va, y_va)
    write_rows(RESULTS / "svm_grid.csv", grid_rows, replace_all=True)
    print(f"best: C={C}, gamma={gamma}; refitting with probability=True ...", flush=True)
    svm = make_svm(C, gamma, probability=True).fit(Xf_sub, y_sub)

    # ---- 5A.4: feature-group ablation ----
    print("feature-group ablation (C fixed to the tuned value, gamma='scale'):")
    write_rows(RESULTS / "feature_ablation.csv", feature_ablation(Xf_sub, y_sub, Xf_va, y_va, C),
               replace_all=True)

    # ---- 5A.1: baseline on raw pixels of the SAME 20k training images ----
    print("loading pixels (20k train subsample + val) ...", flush=True)
    tr_items = split_items("train")
    img_sub = load_images([tr_items[i] for i in sub])
    img_va = load_images(split_items("val"))
    print("baseline grid (C), scored on validation:")
    base_rows, baseline = tune_baseline(pixels_to_vectors(img_sub), y_sub, pixels_to_vectors(img_va), y_va)
    write_rows(RESULTS / "baseline_grid.csv", base_rows, replace_all=True)

    # ---- 5A.5: one metrics function for both models, val + train subsample (overfitting check) ----
    det_base, det_svm = BaselineDetector(baseline), SVMDetector(svm)
    p_svm_va, p_svm_tr = svm.predict_proba(Xf_va)[:, 1], svm.predict_proba(Xf_sub)[:, 1]
    p_base_va = baseline.predict_proba(pixels_to_vectors(img_va))[:, 1]
    p_base_tr = baseline.predict_proba(pixels_to_vectors(img_sub))[:, 1]
    rows = [metric_row(det_base.name, "val", y_va, p_base_va), metric_row(det_svm.name, "val", y_va, p_svm_va),
            metric_row(det_base.name, "train_sub20k", y_sub, p_base_tr),
            metric_row(det_svm.name, "train_sub20k", y_sub, p_svm_tr)]
    write_rows(RESULTS / "val_results.csv", rows)

    # ---- Detector check: images -> features inside the wrapper == cached features path ----
    k = min(300, len(y_va))
    gap_svm = float(np.abs(det_svm.predict_proba(img_va[:k]) - p_svm_va[:k]).max())
    gap_base = float(np.abs(det_base.predict_proba(img_va[:k]) - p_base_va[:k]).max())
    print(f"Detector check on {k} val images: max |difference| SVM {gap_svm:.2e}, baseline {gap_base:.2e}")
    assert gap_svm < 1e-6 and gap_base < 1e-9, "Detector wrapper disagrees with the training path"

    # ---- 5A.6: save to Drive, record hashes in git, reload and verify ----
    h_base = save_model(baseline, Path(weights_dir) / BASELINE_FILE)
    h_svm = save_model(svm, Path(weights_dir) / SVM_FILE)
    update_sha256sums(weights_dir, {BASELINE_FILE: h_base, SVM_FILE: h_svm})
    info = {
        "sklearn_version": sklearn.__version__,
        "train_subsample": {"n": len(sub), "seed": SUBSAMPLE_SEED,
                            "sha256": sha256_file(RESULTS / "train_subsample_20k.idx"),
                            "train_idx_sha256": sha256_file(SPLIT_DIR / "train.idx")},
        "baseline": {"file": BASELINE_FILE, "sha256": h_base, "C": float(baseline[-1].C),
                     "val_accuracy": rows[0]["accuracy"]},
        "svm": {"file": SVM_FILE, "sha256": h_svm, "C": C, "gamma": gamma, "probability": True,
                "features": FEATURE_NAMES, "val_accuracy": rows[1]["accuracy"]},
    }
    (RESULTS / MANIFEST).write_text(json.dumps(info, indent=1))
    r_base, r_svm = load_detectors(weights_dir)
    assert np.array_equal(r_svm.predict_proba(img_va[:k]), det_svm.predict_proba(img_va[:k]))
    assert np.array_equal(r_base.predict_proba(img_va[:k]), det_base.predict_proba(img_va[:k]))
    print("saved + reloaded OK:", BASELINE_FILE, h_base[:12], "|", SVM_FILE, h_svm[:12], "->", weights_dir)

    print("\nvalidation results (threshold 0.5 on P(fake), positive = FAKE):")
    for r in rows:
        print(f"  {r['model']:24s} {r['split']:12s} acc {r['accuracy']:.4f}  prec {r['precision']:.4f}  "
              f"rec {r['recall']:.4f}  F1 {r['f1']:.4f}  AUC {r['roc_auc']:.4f}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 5A: baseline + SVM on train/val (never test).")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR)
    args = ap.parse_args()
    main(args.cache_dir, args.weights_dir)
