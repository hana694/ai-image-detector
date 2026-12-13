"""Stage 5A.2-5A.4: the classical DIP detector = RBF SVM on the 23 hand-crafted features
(16 radial FFT rings + 3 noise-residual stats + 4 GLCM texture values, Stage 3).

- Trained on the fixed 20k stratified train subsample (D3, src/models/common.py): an RBF
  SVM's training time grows roughly with the square of the number of samples, so 90k
  would be ~20x slower than 20k for little gain.
- Pipeline(StandardScaler, SVC): the 23 features have very different ranges (FFT log
  energies ~0.5, residual variance ~0.003, GLCM contrast ~15). The RBF kernel uses
  Euclidean distance, so without scaling GLCM contrast alone would decide every distance.
  The scaler is fitted on the training rows only (inside the pipeline).
- C (how hard margin errors are punished) and gamma (how far one training point's
  influence reaches) are tuned on VALIDATION only, small grid -> results/svm_grid.csv.
- The final model is refitted with probability=True so it outputs P(fake) like every
  other model (Platt scaling: a sigmoid fitted on the SVM decision values).
"""
import time

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.eval.metrics import compute_metrics
from src.features.build import FEATURE_NAMES, feature_vector

SVM_C_GRID = [1.0, 10.0, 100.0]
SVM_GAMMA_GRID = [0.01, 0.03, 0.1]   # 'scale' for 23 standardised features = 1/23 ~ 0.043
SVM_NAME = "svm_rbf_dip_features"
FEATURE_GROUPS = {
    "fft_only": [i for i, n in enumerate(FEATURE_NAMES) if n.startswith("fft_")],
    "residual_only": [i for i, n in enumerate(FEATURE_NAMES) if n.startswith("res_")],
    "glcm_only": [i for i, n in enumerate(FEATURE_NAMES) if n.startswith("glcm_")],
    "all": list(range(len(FEATURE_NAMES))),
}


def make_svm(C: float, gamma, probability: bool = False) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("svc", SVC(kernel="rbf", C=C, gamma=gamma, probability=probability,
                                 random_state=42, cache_size=1000))])


def _fit_and_score(model, X_train, y_train, X_val, y_val) -> dict:
    """Fit, then validation metrics from the decision value (threshold 0 = the SVM's own
    prediction). Probabilities are not needed for choosing C/gamma and would cost ~5x."""
    t0 = time.time()
    model.fit(X_train, y_train)
    fit_s = time.time() - t0
    m = compute_metrics(y_val, model.decision_function(X_val), threshold=0.0)
    return {"fit_seconds": round(fit_s, 1), "n_support_vectors": int(model[-1].n_support_.sum()),
            "val_accuracy": m["accuracy"], "val_f1": m["f1"], "val_roc_auc": m["roc_auc"]}


def tune_svm(X_train, y_train, X_val, y_val, C_grid=SVM_C_GRID, gamma_grid=SVM_GAMMA_GRID):
    """Small C x gamma grid scored on validation.
    Returns (rows for results/svm_grid.csv, best (C, gamma)). Best = highest validation
    accuracy; ties -> higher ROC-AUC."""
    rows, best, best_key = [], None, None
    for C in C_grid:
        for gamma in gamma_grid:
            r = {"C": C, "gamma": gamma, **_fit_and_score(make_svm(C, gamma), X_train, y_train, X_val, y_val)}
            rows.append(r)
            print(f"  SVM C={C:<5} gamma={gamma:<5} val acc {r['val_accuracy']:.4f}  AUC {r['val_roc_auc']:.4f}"
                  f"  ({r['fit_seconds']} s, {r['n_support_vectors']} SV)", flush=True)
            key = (r["val_accuracy"], r["val_roc_auc"])
            if best_key is None or key > best_key:
                best, best_key = (C, gamma), key
    return rows, best


def feature_ablation(X_train, y_train, X_val, y_val, C: float, groups=FEATURE_GROUPS):
    """5A.4: same protocol for every group - the tuned C and gamma='scale'
    (= 1 / number of features after scaling, so it adapts to 16, 3, 4 or 23 inputs).
    Returns rows for results/feature_ablation.csv."""
    rows = []
    for group, cols in groups.items():
        r = {"group": group, "n_features": len(cols), "C": C, "gamma": "scale",
             **_fit_and_score(make_svm(C, "scale"), X_train[:, cols], y_train, X_val[:, cols], y_val)}
        rows.append(r)
        print(f"  ablation {group:14s} ({len(cols):2d} features) val acc {r['val_accuracy']:.4f}"
              f"  AUC {r['val_roc_auc']:.4f}", flush=True)
    return rows


def images_to_features(images: np.ndarray) -> np.ndarray:
    """uint8 (N, 32, 32, 3) -> float32 (N, 23), the exact Stage 3 feature code."""
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise ValueError(f"expected uint8 (N, 32, 32, 3), got {images.dtype} {images.shape}")
    return np.stack([feature_vector(im) for im in images]).astype(np.float32)


class SVMDetector:
    """Detector interface (used by Stage 6): name + predict_proba(uint8 images) -> P(fake) (N,).
    Features are recomputed from the pixels on every call, never taken from the cache,
    so degraded images (Stage 6) get degraded features."""

    def __init__(self, pipeline: Pipeline, name: str = SVM_NAME):
        if not getattr(pipeline[-1], "probability", False):
            raise ValueError("the SVM must be fitted with probability=True")
        self.pipeline, self.name = pipeline, name

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(images_to_features(images))[:, 1]
