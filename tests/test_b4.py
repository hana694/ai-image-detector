"""Bonus B4 tests: output-folder guard, the random JPEG augmentation (range, determinism, same code as
the Stage 6 attack), the augmented CNN loop (resume = uninterrupted, really trains on JPEG copies),
the shared SVM feature memo, the Core sanity check, the summary and THE B4 plot.
Synthetic data, CPU, no dataset needed (~20 s).   Run: pytest tests/test_b4.py -q
"""
import numpy as np
import pytest
import torch

import src.bonus.b4_jpeg_aug as b4
from src.attacks import jpeg
from src.bonus.b4_jpeg_aug import (B4_TITLE, FeatureMemo, augmented_copy, check_b4_dir, core_sanity,
                                   epoch_qualities, plot_b4, random_jpeg, summarise_b4, summary_markdown,
                                   train_aug_seed)
from src.models.train import WEIGHTS_DIR
from src.train import RESULTS


def fake_images(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)


def _tiny_data():
    X = fake_images(48, seed=3)
    y = (np.arange(48) % 2).astype(np.int64)
    X[y == 1, :, :, 0] = 255 - X[y == 1, :, :, 0] // 2
    return X[:32], y[:32], X[32:], y[32:]


def test_b4_never_writes_into_core_folders(tmp_path):
    for bad in (WEIGHTS_DIR, RESULTS, tmp_path / "weights", tmp_path / "bonus_b4_old"):
        with pytest.raises(PermissionError):
            check_b4_dir(bad)
    assert check_b4_dir(tmp_path / "bonus_b4") == tmp_path / "bonus_b4"
    with pytest.raises(PermissionError):               # the trainer checks too
        train_aug_seed(0, *_tiny_data(), WEIGHTS_DIR, max_epochs=1, device="cpu", log=lambda m: None)


def test_epoch_qualities_range_and_determinism():
    q = epoch_qualities(20000, seed=0, epoch=1)
    assert q.min() == 50 and q.max() == 100 and len(np.unique(q)) == 51      # both ends included
    assert abs(q.mean() - 75) < 0.5                                          # uniform
    assert np.array_equal(q, epoch_qualities(20000, 0, 1))                   # same (seed, epoch) -> same
    assert not np.array_equal(q, epoch_qualities(20000, 0, 2))               # new epoch -> new qualities
    assert not np.array_equal(q, epoch_qualities(20000, 1, 1))               # new seed -> new qualities


def test_random_jpeg_uses_the_stage6_attack_code():
    X = fake_images(12)
    q = np.array([50, 100, 75] * 4)
    out = random_jpeg(X, q)
    for i in range(len(X)):
        assert np.array_equal(out[i], jpeg(X[i:i + 1], int(q[i]))[0])
    assert out.dtype == np.uint8 and out.shape == X.shape
    with pytest.raises(ValueError):
        random_jpeg(X, q[:5])
    with pytest.raises(ValueError):
        random_jpeg(X, np.full(12, 101))
    assert np.array_equal(augmented_copy(X, 0, 3), random_jpeg(X, epoch_qualities(12, 0, 3)))


def test_resume_gives_identical_result(tmp_path):
    Xtr, ytr, Xva, yva = _tiny_data()
    kw = dict(batch_size=8, device="cpu", patience=10, log=lambda m: None)
    full = train_aug_seed(0, Xtr, ytr, Xva, yva, tmp_path / "a" / "bonus_b4", max_epochs=2, **kw)
    train_aug_seed(0, Xtr, ytr, Xva, yva, tmp_path / "b" / "bonus_b4", max_epochs=1, **kw)
    resumed = train_aug_seed(0, Xtr, ytr, Xva, yva, tmp_path / "b" / "bonus_b4", max_epochs=2, **kw)
    strip = lambda hist: [{k: v for k, v in h.items() if k != "seconds"} for h in hist]
    assert resumed["epochs_run"] == 2 and strip(full["history"]) == strip(resumed["history"])
    assert (tmp_path / "b" / "bonus_b4" / "cnn_jpegaug_seed0.pt").exists()


def test_training_really_sees_jpeg_copies(tmp_path, monkeypatch):
    """The images the network trains on are the JPEG copies of (seed, epoch), never the clean ones."""
    Xtr, ytr, Xva, yva = _tiny_data()
    seen = []
    real_to_input = b4.to_input
    monkeypatch.setattr(b4, "to_input", lambda t: (seen.append(t.clone()), real_to_input(t))[1])
    train_aug_seed(0, Xtr, ytr, Xva, yva, tmp_path / "bonus_b4", max_epochs=1, batch_size=32, device="cpu",
                   patience=10, log=lambda m: None)
    first_batch = seen[0].numpy()                      # epoch 1, one batch = all 32 images in epoch order
    order = b4.epoch_order(32, 0, 1).numpy()
    assert np.array_equal(first_batch, augmented_copy(Xtr, 0, 1)[order])
    assert not np.array_equal(first_batch, Xtr[order])


def test_feature_memo_computes_once_per_array(monkeypatch):
    calls = []
    monkeypatch.setattr(b4, "images_to_features", lambda im: (calls.append(1), np.zeros((len(im), 23)))[1])
    memo, X = FeatureMemo(), fake_images(4)
    memo(X), memo(X)
    assert len(calls) == 1
    memo(X.copy())                                     # a different array (next attack) -> recomputed
    assert len(calls) == 2


def _rows():
    rows = []
    for model, accs in {"svm_rbf_dip_features": [.90, .84], "svm_jpegaug": [.89, .88],
                        "cnn_seed0": [.94, .89], "cnn_seed1": [.94, .88],
                        "cnn_jpegaug_seed0": [.93, .92], "cnn_jpegaug_seed1": [.935, .915]}.items():
        conds = [("clean", "clean", "-", accs[0])] + [(f"jpeg_q{q}", "jpeg", str(q), accs[0] + (accs[1] - accs[0]) * k / 4)
                                                     for k, q in enumerate((100, 95, 90, 75, 50))]
        for atk, fam, lvl, a in conds:
            rows.append({"model": model, "attack": atk, "family": fam, "level": lvl, "accuracy": a,
                         "acc_drop_vs_clean": accs[0] - a})
    return rows


def test_core_sanity_catches_a_mismatch():
    rows = _rows()
    stored = [{"model": "cnn_seed0", "attack": "clean", "accuracy": "0.9400"},
              {"model": "svm_rbf_dip_features", "attack": "jpeg_q50", "accuracy": "0.8400"}]
    assert core_sanity(rows, stored) == 2
    stored[0]["accuracy"] = "0.9399"
    with pytest.raises(AssertionError):
        core_sanity(rows, stored)


def test_summary_and_plot(tmp_path):
    s = summarise_b4(_rows())
    get = {(r["family"], r["variant"], r["attack"]): r for r in s}
    assert get[("cnn", "core", "jpeg_q50")]["n_models"] == 2
    assert get[("cnn", "core", "jpeg_q50")]["drop_mean"] == pytest.approx(0.055)
    assert get[("cnn", "b4", "jpeg_q50")]["drop_mean"] == pytest.approx(0.015)
    assert get[("svm", "b4", "clean")]["accuracy_std"] == 0.0
    md = summary_markdown(s)
    assert B4_TITLE in md and "validation" in md.lower() and "test set" in md
    out = tmp_path / "fig.png"
    plot_b4(s, out, 10000)
    assert out.exists() and out.stat().st_size > 0
