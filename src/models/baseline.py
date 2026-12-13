"""Stage 5A.1: baseline = logistic regression on flattened raw pixels (D8: not k-NN).

Why a baseline at all: it shows how much of the task is solvable WITHOUT any image
processing. If the SVM on DIP features (5A.2) or the CNN (5B) cannot beat it, the
features/architecture add nothing.

Input: uint8 RGB (N, 32, 32, 3) -> float32 in [0, 1] -> flattened to 3,072 values.
Model: Pipeline(StandardScaler, LogisticRegression). The scaler sits INSIDE the pipeline,
so it is fitted on the training rows only and reapplied unchanged to anything predicted.
C (inverse regularisation strength) is picked on validation from a small grid.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.eval.metrics import compute_metrics

BASELINE_C_GRID = [0.001, 0.01, 0.1, 1.0]
BASELINE_NAME = "baseline_logreg_pixels"


def pixels_to_vectors(images: np.ndarray) -> np.ndarray:
    """uint8 (N, 32, 32, 3) -> float32 (N, 3072) in [0, 1]."""
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise ValueError(f"expected uint8 (N, 32, 32, 3), got {images.dtype} {images.shape}")
    return images.reshape(len(images), -1).astype(np.float32) / 255.0


def make_baseline(C: float) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("logreg", LogisticRegression(C=C, max_iter=2000, random_state=42))])


def tune_baseline(X_train, y_train, X_val, y_val, grid=BASELINE_C_GRID):
    """Fit one pipeline per C on train, score on validation.
    Returns (rows for results/baseline_grid.csv, best fitted pipeline).
    Best = highest validation accuracy; ties -> higher ROC-AUC."""
    rows, best, best_key = [], None, None
    for C in grid:
        model = make_baseline(C).fit(X_train, y_train)
        m = compute_metrics(y_val, model.predict_proba(X_val)[:, 1])
        rows.append({"C": C, "n_iter": int(model[-1].n_iter_[0]),
                     "train_accuracy": float((model.predict(X_train) == y_train).mean()),
                     "val_accuracy": m["accuracy"], "val_roc_auc": m["roc_auc"]})
        print(f"  baseline C={C:<6} val acc {m['accuracy']:.4f}  AUC {m['roc_auc']:.4f}", flush=True)
        key = (m["accuracy"], m["roc_auc"])
        if best_key is None or key > best_key:
            best, best_key = model, key
    return rows, best


class BaselineDetector:
    """Detector interface (used by Stage 6): name + predict_proba(uint8 images) -> P(fake) (N,)."""

    def __init__(self, pipeline: Pipeline, name: str = BASELINE_NAME):
        self.pipeline, self.name = pipeline, name

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(pixels_to_vectors(images))[:, 1]
