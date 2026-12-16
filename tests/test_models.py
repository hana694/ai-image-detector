"""Stage 5A tests: shared metrics, fixed subsample, scaler-on-train, Detector wrappers,
saving/loading (synthetic data, no dataset needed).

Run: pytest tests/test_models.py -q
"""
import csv

import numpy as np
import pytest

from src.eval.metrics import compute_metrics, write_rows
from src.features.build import FEATURE_NAMES
from src.models.baseline import BaselineDetector, make_baseline, pixels_to_vectors
from src.models.classical import (FEATURE_GROUPS, SVMDetector, images_to_features, make_svm,
                                  tune_svm)
from src.models.common import load_images, load_model, save_model, stratified_subsample, update_sha256sums


def test_metrics_hand_computed():
    y = [0, 0, 1, 1, 1]
    p = [0.1, 0.6, 0.4, 0.8, 0.9]          # predictions at 0.5: 0 1 0 1 1
    m = compute_metrics(y, p)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 2)
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["roc_auc"] == pytest.approx(5 / 6)   # 5 of 6 (fake, real) pairs ranked correctly


def test_metrics_threshold_and_checks():
    m = compute_metrics([0, 1], [-0.3, 0.2], threshold=0.0)   # SVM decision values
    assert m["accuracy"] == 1.0 and m["roc_auc"] == 1.0
    assert compute_metrics([0, 1], [0.9, 0.1])["roc_auc"] == 0.0   # perfectly wrong ranking
    with pytest.raises(ValueError):
        compute_metrics([0, 1, 1], [0.2, 0.7])


def test_write_rows_replaces_same_key_only(tmp_path):
    f = tmp_path / "r.csv"
    write_rows(f, [{"model": "a", "split": "val", "accuracy": 0.5}, {"model": "b", "split": "val", "accuracy": 0.6}])
    write_rows(f, [{"model": "a", "split": "val", "accuracy": 0.7}])
    rows = list(csv.DictReader(open(f)))
    assert len(rows) == 2
    assert {r["model"]: r["accuracy"] for r in rows} == {"a": "0.7000", "b": "0.6000"}
    write_rows(f, [{"model": "c", "split": "val", "accuracy": 0.1}], replace_all=True)
    assert len(list(csv.DictReader(open(f)))) == 1


def test_subsample_fixed_balanced_sorted():
    y = np.array([0] * 300 + [1] * 500)
    a, b = stratified_subsample(y, 200, seed=42), stratified_subsample(y, 200, seed=42)
    assert np.array_equal(a, b)                              # same seed -> same images
    assert len(np.unique(a)) == 200 and np.all(np.diff(a) > 0)
    assert (y[a] == 0).sum() == 100 and (y[a] == 1).sum() == 100
    assert not np.array_equal(a, stratified_subsample(y, 200, seed=1))
    with pytest.raises(ValueError):
        stratified_subsample(y, 700)                         # only 300 REAL available


def test_feature_groups_partition_the_23_features():
    sizes = {g: len(c) for g, c in FEATURE_GROUPS.items()}
    assert sizes == {"fft_only": 16, "residual_only": 3, "glcm_only": 4, "all": 23}
    parts = FEATURE_GROUPS["fft_only"] + FEATURE_GROUPS["residual_only"] + FEATURE_GROUPS["glcm_only"]
    assert sorted(parts) == list(range(len(FEATURE_NAMES)))


def test_scaler_is_fitted_on_train_only():
    rng = np.random.default_rng(0)
    X_tr, X_va = rng.normal(5, 2, (200, 4)), rng.normal(-3, 9, (100, 4))
    y_tr = (X_tr[:, 0] > 5).astype(int)
    model = make_svm(1.0, "scale").fit(X_tr, y_tr)
    model.decision_function(X_va)                            # predicting must not refit the scaler
    assert np.allclose(model[0].mean_, X_tr.mean(axis=0))
    assert np.allclose(model[0].scale_, X_tr.std(axis=0))


def test_svm_grid_learns_separable_blobs():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 1, (150, 5)), rng.normal(3, 1, (150, 5))])
    y = np.array([0] * 150 + [1] * 150)
    order = rng.permutation(300)
    X, y = X[order], y[order]
    rows, best = tune_svm(X[:200], y[:200], X[200:], y[200:], C_grid=[1, 10], gamma_grid=[0.1, 0.3])
    assert len(rows) == 4 and best in {(C, g) for C in (1, 10) for g in (0.1, 0.3)}
    assert max(r["val_accuracy"] for r in rows) > 0.95


def _random_images(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 32, 32, 3), dtype=np.uint8)


def test_detectors_follow_the_interface(tmp_path):
    imgs, y = _random_images(40), np.array([0, 1] * 20)
    base = make_baseline(0.1).fit(pixels_to_vectors(imgs), y)
    feats = images_to_features(imgs)
    assert feats.shape == (40, 23)
    with pytest.raises(ValueError):
        SVMDetector(make_svm(1.0, "scale").fit(feats, y))   # no probability=True -> refused
    svm = make_svm(1.0, "scale", probability=True).fit(feats, y)
    for det in (BaselineDetector(base), SVMDetector(svm)):
        p = det.predict_proba(imgs[:7])
        assert isinstance(det.name, str) and p.shape == (7,) and np.all((p >= 0) & (p <= 1))
        with pytest.raises(ValueError):
            det.predict_proba(imgs[:7].astype(np.float32))  # raw uint8 images only
    assert np.allclose(SVMDetector(svm).predict_proba(imgs), svm.predict_proba(feats)[:, 1])

    # saving: identical predictions after reload, and a changed file is refused
    h = save_model(svm, tmp_path / "svm.joblib")
    again = SVMDetector(load_model(tmp_path / "svm.joblib", h))
    assert np.array_equal(again.predict_proba(imgs), SVMDetector(svm).predict_proba(imgs))
    with pytest.raises(ValueError):
        load_model(tmp_path / "svm.joblib", "0" * 64)


def test_sha256sums_keeps_other_files(tmp_path):
    (tmp_path / "SHA256SUMS.txt").write_text("abc  cnn_seed0.pt\nold  svm_rbf.joblib\n")
    update_sha256sums(tmp_path, {"svm_rbf.joblib": "new", "baseline_logreg.joblib": "def"})
    lines = (tmp_path / "SHA256SUMS.txt").read_text().splitlines()
    assert lines == ["def  baseline_logreg.joblib", "abc  cnn_seed0.pt", "new  svm_rbf.joblib"]


def test_load_images_refuses_test_folder(tmp_path):
    from PIL import Image
    for split in ("train", "test"):
        d = tmp_path / split / "REAL"
        d.mkdir(parents=True)
        Image.fromarray(np.zeros((32, 32, 3), np.uint8)).save(d / "0.jpg")
    assert load_images([(tmp_path / "train" / "REAL" / "0.jpg", 0)]).shape == (1, 32, 32, 3)
    with pytest.raises(PermissionError):
        load_images([(tmp_path / "test" / "REAL" / "0.jpg", 0)])
    assert load_images([(tmp_path / "test" / "REAL" / "0.jpg", 0)], allow_test=True).shape == (1, 32, 32, 3)
