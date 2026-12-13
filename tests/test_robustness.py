"""Stage 6.3 tests: attacks behave as specified and the runner scores DEGRADED pixels
(synthetic images, no dataset or saved model needed).

Run: pytest tests/test_robustness.py -q
"""
import numpy as np
import pytest

from src.attacks import Attack, all_attacks, blur, gaussian_noise, identity, jpeg, psnr, resize
from src.eval.metrics import compute_metrics
from src.eval.robustness import run_robustness, sanity_checks
from src.features.fft import log_spectrum, radial_profile
from src.preprocess import preprocess


def smooth_images(n=12, seed=0):
    """Natural-ish test images: random low-frequency colour patterns + a little grey texture
    (texture shared by the 3 channels, like real photos where detail is mostly in brightness;
    independent per-channel noise would be wiped out by 4:2:0 chroma subsampling)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:32, 0:32] / 32.0
    out = np.empty((n, 32, 32, 3), np.uint8)
    for i in range(n):
        f = rng.uniform(0.5, 3, size=(3, 2))
        img = [128 + 80 * np.sin(2 * np.pi * (f[c, 0] * xx + f[c, 1] * yy)) for c in range(3)]
        out[i] = np.clip(np.stack(img, -1) + rng.normal(0, 6, (32, 32, 1)), 0, 255).astype(np.uint8)
    return out


class MeanBrightnessDetector:
    """Toy detector: P(fake) from mean brightness. Records what it was given."""
    name = "toy_brightness"

    def __init__(self):
        self.seen = []

    def predict_proba(self, images):
        self.seen.append(images.copy())
        return images.reshape(len(images), -1).mean(1) / 255.0


def test_every_attack_keeps_shape_and_dtype():
    imgs = smooth_images()
    names = [a.name for a in all_attacks()]
    assert len(names) == len(set(names)) == 12
    for atk in all_attacks():
        out = atk.apply(imgs)
        assert out.shape == imgs.shape and out.dtype == np.uint8, atk.name
    with pytest.raises(ValueError):
        jpeg(imgs.astype(np.float32), 90)


def test_identity_is_exact_and_others_change_pixels():
    imgs = smooth_images()
    assert np.array_equal(identity(imgs), imgs) and psnr(imgs, identity(imgs)) == float("inf")
    for atk in all_attacks()[1:]:
        assert not np.array_equal(atk.apply(imgs), imgs), atk.name


def test_stronger_attacks_change_more():
    imgs = smooth_images()
    assert psnr(imgs, jpeg(imgs, 50)) < psnr(imgs, jpeg(imgs, 90)) < psnr(imgs, jpeg(imgs, 100))
    assert psnr(imgs, jpeg(imgs, 50), luma=True) < psnr(imgs, jpeg(imgs, 90), luma=True)
    assert psnr(imgs, blur(imgs, 1.0)) < psnr(imgs, blur(imgs, 0.5))
    assert psnr(imgs, resize(imgs, 0.5)) < psnr(imgs, resize(imgs, 0.75))
    assert psnr(imgs, gaussian_noise(imgs, 5)) < psnr(imgs, gaussian_noise(imgs, 2))
    # Q100 keeps brightness almost exactly; RGB PSNR is lower because 4:2:0 chroma
    # subsampling still averages colour over 2x2 blocks
    assert psnr(imgs, jpeg(imgs, 100), luma=True) > 45


def test_blur_and_resize_remove_high_frequencies():
    imgs = smooth_images()
    def hf(x):   # mean log energy in the 4 highest rings
        return np.mean([radial_profile(log_spectrum(preprocess(im)))[12:].mean() for im in x])
    assert hf(blur(imgs, 1.0)) < hf(imgs)
    assert hf(resize(imgs, 0.5)) < hf(imgs)


def test_noise_is_deterministic():
    imgs = smooth_images()
    assert np.array_equal(gaussian_noise(imgs, 5), gaussian_noise(imgs, 5))


def test_runner_identity_gives_exact_clean_metrics():
    imgs, labels = smooth_images(20), np.array([0, 1] * 10)
    det = MeanBrightnessDetector()
    rows = run_robustness([det], imgs, labels, attacks=[all_attacks()[0]], log=lambda *a: None)
    direct = compute_metrics(labels, det.predict_proba(imgs))
    assert rows[0]["accuracy"] == direct["accuracy"] and rows[0]["roc_auc"] == direct["roc_auc"]
    assert rows[0]["acc_drop_vs_clean"] == 0.0


def test_runner_feeds_degraded_pixels_not_clean_ones():
    imgs, labels = smooth_images(20), np.array([0, 1] * 10)
    det = MeanBrightnessDetector()
    darken = Attack("darken", "test", "1", lambda x: (x // 2).astype(np.uint8))
    run_robustness([det], imgs, labels, attacks=[all_attacks()[0], darken], log=lambda *a: None)
    assert np.array_equal(det.seen[0], imgs)
    assert np.array_equal(det.seen[1], imgs // 2)    # the detector really saw the attacked images


def test_runner_rejects_test_split_and_bad_detectors():
    imgs, labels = smooth_images(4), np.array([0, 1, 0, 1])
    with pytest.raises(PermissionError):
        run_robustness([MeanBrightnessDetector()], imgs, labels, split="test")

    class Broken:
        name = "broken"
        def predict_proba(self, images):
            return np.full(len(images), 1.5)
    with pytest.raises(ValueError):
        run_robustness([Broken()], imgs, labels, attacks=all_attacks()[:1], log=lambda *a: None)


def test_sanity_checks_catch_a_mismatch(tmp_path):
    rows = [{"model": "m", "attack": "clean", "accuracy": 0.9},
            {"model": "m", "attack": "jpeg_q100", "accuracy": 0.895}]
    f = tmp_path / "val_results.csv"
    f.write_text("model,split,accuracy\nm,val,0.9000\n")
    assert all("OK" in m for m in sanity_checks(rows, f))
    f.write_text("model,split,accuracy\nm,val,0.8000\n")
    with pytest.raises(AssertionError):
        sanity_checks(rows, f)
