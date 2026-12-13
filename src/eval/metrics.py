"""Stage 5A.5: the ONE metrics file used for every model (baseline, SVM, later the CNN).

Positive class = FAKE (label 1), so precision/recall/F1 answer "how good are we at
catching AI-generated images". Every model hands in a score per image where higher
means "more likely fake":
  - P(fake) in [0, 1]          -> threshold 0.5 (predict_proba of any Detector)
  - an SVM decision value      -> threshold 0.0 (used only inside the C/gamma grid)
ROC-AUC uses the raw scores (no threshold), so it measures ranking quality only.
"""
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc", "tn", "fp", "fn", "tp"]


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """All metrics for one model on one image set. Prediction = FAKE when score >= threshold."""
    y_true = np.asarray(y_true).astype(int).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if y_true.shape != scores.shape:
        raise ValueError(f"{y_true.shape[0]} labels but {scores.shape[0]} scores")
    if not np.isfinite(scores).all():
        raise ValueError("non-finite scores")
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores) if both_classes else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _fmt(v) -> str:
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def write_rows(path: Path, rows: List[dict], key=("model", "split"), replace_all: bool = False) -> None:
    """Write result rows to a CSV.
    replace_all=True: the file is rewritten with exactly these rows (grids, ablation).
    Otherwise rows already in the file with the same key (e.g. model + split) are replaced
    and all other rows are kept, so re-running a stage never duplicates rows and models
    added later (the CNN) can append to the same val_results.csv."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = []
    if path.exists() and not replace_all:
        with open(path, newline="") as f:
            old = list(csv.DictReader(f))
    new_keys = {tuple(_fmt(r[k]) for k in key) for r in rows} if old else set()
    kept = [r for r in old if tuple(r.get(k, "") for k in key) not in new_keys]
    fields = list(dict.fromkeys([c for r in rows for c in r] + [c for r in kept for c in r]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in kept + rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})
