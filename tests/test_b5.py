"""Bonus B5 tests: the 4th channel equals the Stage 3 spectrum, the network shape and parameter count,
save/load with the normalisation buffers, the detector contract, resume = uninterrupted, the folder
guard and the summary. Synthetic data, CPU (~15 s).   Run: pytest tests/test_b5.py -q
"""
import numpy as np
import pytest
import torch

from src.bonus.b5_hybrid_fft import (B5_TITLE, HybridCNN, HybridDetector, b5_core_sanity, b5_summary_markdown,
                                     check_b5_dir, grey_bt601, load_hybrid, log_spectrum_batch, plot_b5,
                                     spectrum_stats, summarise_b5, train_hybrid_seed)
from src.features.fft import log_spectrum
from src.models.cnn import CifakeCNN, count_parameters, save_cnn
from src.models.common import sha256_of
from src.models.train import WEIGHTS_DIR
from src.preprocess import preprocess


def fake_images(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)


def test_fourth_channel_is_the_stage3_spectrum():
    X = fake_images(300)
    g = grey_bt601(torch.from_numpy(X)).numpy()
    for i in range(len(X)):
        assert np.array_equal(g[i], preprocess(X[i]))                     # bit-identical grey (OpenCV rounding)
    s = log_spectrum_batch(torch.from_numpy(X)).numpy()
    for i in range(0, len(X), 30):
        assert np.allclose(s[i], log_spectrum(preprocess(X[i])), atol=1e-4)


def test_network_shape_and_size():
    m = HybridCNN()
    assert count_parameters(m) - count_parameters(CifakeCNN()) == 128 * 3 * 3      # one more input channel
    x = m.make_input(torch.from_numpy(fake_images(5)))
    assert x.shape == (5, 4, 32, 32) and m(x).shape == (5,)
    assert torch.equal(x[:, :3], torch.from_numpy(fake_images(5)).permute(0, 3, 1, 2).float() / 255)


def test_spectrum_stats_standardise(tmp_path):
    X = fake_images(200, seed=1)
    mean, std = spectrum_stats(X, device="cpu", batch=64)
    m = HybridCNN(spec_mean=mean, spec_std=std)
    spec = m.make_input(torch.from_numpy(X))[:, 3]
    assert spec.mean(0).abs().max() < 1e-3 and (spec.std(0, unbiased=False) - 1).abs().max() < 1e-3
    path = tmp_path / "h.pt"
    save_cnn(m, path, seed=0)
    again = load_hybrid(path, sha256_of(path), device="cpu")
    assert torch.equal(again.spec_mean, mean) and torch.equal(again.spec_std, std)
    with pytest.raises(ValueError):
        load_hybrid(path, "0" * 64, device="cpu")
    p = HybridDetector(again, "hybrid_fft_seed0", device="cpu").predict_proba(fake_images(7))
    assert p.shape == (7,) and np.all((p >= 0) & (p <= 1))
    with pytest.raises(ValueError):
        HybridDetector(again, "x", device="cpu").predict_proba(np.zeros((2, 32, 32, 3), np.float32))


def _tiny():
    X = fake_images(48, seed=3)
    y = (np.arange(48) % 2).astype(np.int64)
    X[y == 1, :, :, 0] = 255 - X[y == 1, :, :, 0] // 2
    return X[:32], y[:32], X[32:], y[32:]


def test_resume_and_folder_guard(tmp_path):
    Xtr, ytr, Xva, yva = _tiny()
    mean, std = spectrum_stats(Xtr, device="cpu")
    kw = dict(batch_size=8, device="cpu", patience=10, log=lambda m: None)
    full = train_hybrid_seed(0, Xtr, ytr, Xva, yva, tmp_path / "a" / "bonus_b5", mean, std, max_epochs=2, **kw)
    train_hybrid_seed(0, Xtr, ytr, Xva, yva, tmp_path / "b" / "bonus_b5", mean, std, max_epochs=1, **kw)
    res = train_hybrid_seed(0, Xtr, ytr, Xva, yva, tmp_path / "b" / "bonus_b5", mean, std, max_epochs=2, **kw)
    strip = lambda h: [{k: v for k, v in e.items() if k != "seconds"} for e in h]
    assert strip(full["history"]) == strip(res["history"])
    with pytest.raises(PermissionError):
        train_hybrid_seed(0, Xtr, ytr, Xva, yva, WEIGHTS_DIR, mean, std, max_epochs=1, **kw)
    with pytest.raises(PermissionError):
        check_b5_dir(tmp_path / "results")


def test_summary_sanity_and_plot(tmp_path):
    rows = []
    for model, base, q50 in (("cnn_seed0", .94, .89), ("cnn_seed1", .94, .88), ("hybrid_fft_seed0", .95, .91),
                             ("hybrid_fft_seed1", .95, .92)):
        for k, atk in enumerate(["clean", "jpeg_q100", "jpeg_q95", "jpeg_q90", "jpeg_q75", "jpeg_q50"]):
            a = base if atk != "jpeg_q50" else q50
            rows.append({"model": model, "attack": atk, "accuracy": a, "acc_drop_vs_clean": base - a, "roc_auc": .98})
    s = summarise_b5(rows)
    get = {(r["variant"], r["attack"]): r for r in s}
    assert get[("hybrid", "jpeg_q50")]["drop_mean"] == pytest.approx(0.035)
    md = b5_summary_markdown(s, 10000)
    assert B5_TITLE in md and "+1.00" in md
    plot_b5(s, tmp_path / "f.png", 10000)
    assert (tmp_path / "f.png").stat().st_size > 0
    assert b5_core_sanity(rows, [{"model": "cnn_seed0", "attack": "clean", "accuracy": "0.9400"}]) == 1
    with pytest.raises(AssertionError):
        b5_core_sanity(rows, [{"model": "cnn_seed0", "attack": "clean", "accuracy": "0.9300"}])
