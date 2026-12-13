"""Stage 5B tests: CNN shapes and size, Keras initialisation, the CNNDetector contract,
save/load with SHA-256, deterministic shuffling, resume from checkpoint, the test-split
refusal and the D9/D10 rules (synthetic data, CPU, no dataset needed, ~20 s).

Run: pytest tests/test_cnn.py -q
"""
import json
import math

import numpy as np
import pytest
import torch

from src.models.cnn import (CNN_MANIFEST, CNNDetector, CifakeCNN, count_parameters, keras_init,
                            load_cnn, load_cnn_detector, save_cnn, to_input)
from src.models.common import sha256_of
from src.train import classify_d9, epoch_order, load_split_images, median_seed, train_one_seed


def fake_images(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)


def test_output_shape_and_layer_shapes():
    model = CifakeCNN().eval()
    x = to_input(torch.from_numpy(fake_images(5)))
    assert x.shape == (5, 3, 32, 32) and float(x.max()) <= 1.0 and float(x.min()) >= 0.0
    assert model(x).shape == (5,)                                     # one logit per image
    assert model.features(x).shape == (5, 128, 6, 6)                  # 32 -> 30 -> 15 -> 13 -> 6
    feats = {}
    h = model.gradcam_layer.register_forward_hook(lambda m, i, o: feats.setdefault("a", o))
    model(x)
    h.remove()
    assert feats["a"].shape == (5, 128, 13, 13)                       # Grad-CAM map (Stage 7)


def test_parameter_count_matches_hand_calculation():
    # conv1 3*3*3*128+128, conv2 3*3*128*128+128, dense 6*6*128+1
    assert count_parameters(CifakeCNN()) == 3_584 + 147_584 + 4_609 == 155_777
    fig5 = CifakeCNN(conv_filters=(32, 32), dense_units=(64,))       # the paper's Figure 5 variant
    assert fig5(to_input(torch.from_numpy(fake_images(2)))).shape == (2,)


def test_keras_initialisation():
    torch.manual_seed(0)
    model = CifakeCNN()
    conv = model.features[0]
    limit = math.sqrt(6 / (3 * 9 + 128 * 9))                          # Glorot uniform bound
    assert float(conv.weight.detach().abs().max()) <= limit + 1e-7
    assert all(float(m.bias.detach().abs().max()) == 0 for m in model.modules() if hasattr(m, "bias") and m.bias is not None)
    keras_init(model)                                                 # idempotent rule, no error


def test_detector_contract():
    det = CNNDetector(CifakeCNN(), device="cpu", batch_size=7)
    imgs = fake_images(20)
    p = det.predict_proba(imgs)
    assert det.name == "cnn_reference"
    assert isinstance(p, np.ndarray) and p.shape == (20,) and np.isfinite(p).all()
    assert p.min() >= 0 and p.max() <= 1
    # batch size must not change the result (6.6 sanity check depends on identical numbers)
    p_big = CNNDetector(det.model, device="cpu", batch_size=1000).predict_proba(imgs)
    np.testing.assert_allclose(p, p_big, atol=1e-6)
    with pytest.raises(ValueError):
        det.predict_proba(imgs.astype(np.float32))
    with pytest.raises(ValueError):
        det.predict_proba(imgs[:, :16])


def test_save_load_and_manifest(tmp_path):
    model = CifakeCNN()
    path = tmp_path / "cnn_seed1.pt"
    save_cnn(model, path, seed=1, epoch=3)
    h = sha256_of(path)
    again = load_cnn(path, h, device="cpu")
    x = to_input(torch.from_numpy(fake_images(4)))
    assert torch.equal(model.eval()(x), again(x))
    with pytest.raises(ValueError):
        load_cnn(path, "0" * 64, device="cpu")
    (tmp_path / CNN_MANIFEST).write_text(json.dumps(
        {"reference_seed": 1, "seeds": {"1": {"file": "cnn_seed1.pt", "sha256": h}}}))
    assert load_cnn_detector(tmp_path, tmp_path, device="cpu").name == "cnn_reference"
    assert load_cnn_detector(tmp_path, tmp_path, seed=1, device="cpu").name == "cnn_seed1"


def test_epoch_order_is_deterministic():
    a, b = epoch_order(100, 2, 5), epoch_order(100, 2, 5)
    assert torch.equal(a, b) and sorted(a.tolist()) == list(range(100))
    assert not torch.equal(a, epoch_order(100, 2, 6))
    assert not torch.equal(a, epoch_order(100, 3, 5))


def _tiny_data():
    X = fake_images(48, seed=1)
    y = (np.arange(48) % 2).astype(np.int64)
    X[y == 1, :, :, 0] = 255 - X[y == 1, :, :, 0] // 2          # a learnable difference
    return X[:32], y[:32], X[32:], y[32:]


def test_resume_gives_identical_result(tmp_path):
    """Interrupted after epoch 1 and resumed == trained 2 epochs in one go."""
    Xtr, ytr, Xva, yva = _tiny_data()
    kw = dict(batch_size=8, device="cpu", patience=10, log=lambda m: None)
    full = train_one_seed(0, Xtr, ytr, Xva, yva, tmp_path / "a", max_epochs=2, **kw)
    train_one_seed(0, Xtr, ytr, Xva, yva, tmp_path / "b", max_epochs=1, **kw)      # "disconnect"
    resumed = train_one_seed(0, Xtr, ytr, Xva, yva, tmp_path / "b", max_epochs=2, **kw)
    strip = lambda hist: [{k: v for k, v in h.items() if k != "seconds"} for h in hist]   # wall time differs
    assert resumed["epochs_run"] == 2 and strip(full["history"]) == strip(resumed["history"])
    ca = torch.load(tmp_path / "a" / "checkpoints" / "cnn_seed0_last.pt", weights_only=True)
    cb = torch.load(tmp_path / "b" / "checkpoints" / "cnn_seed0_last.pt", weights_only=True)
    assert all(torch.equal(ca["model"][k], cb["model"][k]) for k in ca["model"])
    assert (tmp_path / "b" / "cnn_seed0.pt").exists()


def test_early_stopping_stops(tmp_path):
    Xtr, ytr, Xva, yva = _tiny_data()
    r = train_one_seed(1, Xtr, ytr, Xva, yva, tmp_path, max_epochs=30, patience=1, batch_size=8,
                       device="cpu", log=lambda m: None)
    assert r["stopped_early"] or r["epochs_run"] == 30
    assert 1 <= r["best_epoch"] <= r["epochs_run"]
    if r["stopped_early"]:
        assert r["epochs_run"] - r["best_epoch"] == 1


def test_test_split_refused():
    with pytest.raises(PermissionError):
        load_split_images("test")


def test_d9_and_median_seed():
    assert classify_d9(0.9298) == "reproduced" and classify_d9(0.8998) == "reproduced"
    assert classify_d9(0.885) == "partially reproduced"
    assert classify_d9(0.85).startswith("not reproduced")
    assert median_seed({0: 0.91, 1: 0.93, 2: 0.92}) == 2
    assert median_seed({0: 0.92, 1: 0.92, 2: 0.90}) == 0
