"""Stage 7 tests: hand-written Grad-CAM (shapes, range, hooks removed, agreement with a direct
autograd computation, logit sign for REAL vs FAKE), centre share and the image selection.
Synthetic data, CPU, no dataset needed.

Run: pytest tests/test_gradcam.py -q
"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.explain.gradcam import GradCAM, centre_share, select_groups
from src.models.cnn import CifakeCNN, to_input


def images(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)


def model(seed=0):
    torch.manual_seed(seed)
    return CifakeCNN().eval()


def test_shapes_range_and_hooks_removed():
    m = model()
    cam = GradCAM(m)
    maps, logits = cam.maps(images(6), target="predicted", batch_size=4)
    assert maps.shape == (6, 32, 32) and logits.shape == (6,)
    assert maps.min() >= 0 and maps.max() <= 1 + 1e-6
    assert np.all((maps.max(axis=(1, 2)) == 0) | np.isclose(maps.max(axis=(1, 2)), 1.0, atol=1e-5))
    native, _ = cam.maps(images(3), target="fake", upsample=False)
    assert native.shape == (3, 13, 13)
    assert len(m.gradcam_layer._forward_hooks) == 0          # hook removed after every call


def test_matches_direct_autograd():
    """Grad-CAM of one image computed by hand with torch.autograd.grad."""
    m = model(1)
    img = images(1, seed=3)
    x = to_input(torch.from_numpy(img))
    feats = m.features[:5](x)                                 # up to the ReLU after conv 2 (gradcam_layer)
    feats.retain_grad()
    z = m.classifier(m.features[5](feats)).squeeze(1)
    (g,) = torch.autograd.grad(z.sum(), feats)
    alpha = g.mean(dim=(2, 3), keepdim=True)
    ref = F.relu((alpha * feats).sum(1))[0].detach().numpy()
    ref = ref / max(ref.max(), 1e-12)
    ours, _ = GradCAM(m).maps(img, target="fake", upsample=False)
    np.testing.assert_allclose(ours[0], ref, atol=1e-5)


def test_real_and_fake_maps_are_complementary():
    """score(REAL) = -logit, so the weights flip sign: where one class map is positive the other is 0."""
    cam = GradCAM(model(2))
    imgs = images(5, seed=4)
    fake, _ = cam.maps(imgs, target="fake", upsample=False)
    real, _ = cam.maps(imgs, target="real", upsample=False)
    assert np.all(fake * real == 0)
    pred, z = cam.maps(imgs, target="predicted", upsample=False)
    for i in range(5):
        np.testing.assert_allclose(pred[i], fake[i] if z[i] >= 0 else real[i], atol=1e-6)
    lab = (z >= 0).astype(int)                                # "true" labels = predictions here
    true, _ = cam.maps(imgs, target="true", labels=lab, upsample=False)
    np.testing.assert_allclose(true, pred, atol=1e-6)
    with pytest.raises(ValueError):
        cam.maps(imgs, target="true")


def test_centre_share():
    even = np.ones((1, 32, 32))
    centre = np.zeros((1, 32, 32)); centre[0, 8:24, 8:24] = 1
    border = 1 - centre
    s = centre_share(np.concatenate([even, centre, border]))
    np.testing.assert_allclose(s, [0.25, 1.0, 0.0])


def test_select_groups():
    labels = np.array([0] * 30 + [1] * 30)
    pred = labels.copy(); pred[:5] = 1; pred[30:33] = 0       # 5 real->fake, 3 fake->real
    g = select_groups(labels, pred, n=8)
    assert len(g["correct_real"]) == 8 and np.all((labels[g["correct_real"]] == 0) & (pred[g["correct_real"]] == 0))
    assert len(g["correct_fake"]) == 8 and np.all((labels[g["correct_fake"]] == 1) & (pred[g["correct_fake"]] == 1))
    mis = g["misclassified"]
    assert len(mis) == 7 and np.all(labels[mis] != pred[mis])   # only 3 fake->real exist: 4 + 3
    again = select_groups(labels, pred, n=8)
    assert all(np.array_equal(g[k], again[k]) for k in g)       # fixed seed -> same images


def test_upsampled_map_uses_receptive_field_geometry():
    """P3-1 fix: the 32x32 map = the 13x13 map resized with cells at pixel 2j + 3.5 (not plain bilinear)."""
    from src.explain.geometry import cell_centres, resize_matrix, upsample
    cam = GradCAM(model(5))
    imgs = images(3, seed=6)
    native, _ = cam.maps(imgs, target="fake", upsample=False)
    full, _ = cam.maps(imgs, target="fake", upsample=True)
    ref = upsample(native, resize_matrix(cell_centres(2, 32), 32))
    peak = ref.max(axis=(1, 2), keepdims=True)
    np.testing.assert_allclose(full, ref / np.maximum(peak, 1e-12), atol=1e-5)
