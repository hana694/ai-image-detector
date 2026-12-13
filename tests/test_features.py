"""Stage 3.7 tests for preprocessing and features (synthetic images, no dataset needed).

Run: pytest tests/test_features.py -q
"""
import numpy as np
import pytest

from src.features.build import FEATURE_NAMES, build_cache, feature_vector
from src.features.fft import log_spectrum, radial_profile
from src.features.residual import noise_residual, residual_features
from src.features.texture import texture_features
from src.preprocess import preprocess

N = 32


def sine_image(cycles: int, axis: int = 1) -> np.ndarray:
    """A pure horizontal (axis=1) or vertical (axis=0) sine with `cycles` periods per image."""
    t = np.arange(N) / N
    wave = np.sin(2 * np.pi * cycles * t)
    return np.tile(wave, (N, 1)) if axis == 1 else np.tile(wave[:, None], (1, N))


@pytest.mark.parametrize("cycles", [2, 4, 8, 12])
def test_sine_peaks_at_known_frequency(cycles):
    spec = log_spectrum(sine_image(cycles))
    c = N // 2
    # the two strongest coefficients sit cycles steps left/right of the centre (DC)
    top2 = np.argsort(spec.ravel())[-2:]
    peaks = {tuple(int(v) for v in np.unravel_index(i, spec.shape)) for i in top2}
    assert peaks == {(c, c - cycles), (c, c + cycles)}
    # and the radial profile peaks in ring `cycles`
    assert int(np.argmax(radial_profile(spec))) == cycles


def test_sine_direction_does_not_change_radial_profile():
    a = radial_profile(log_spectrum(sine_image(4, axis=1)))
    b = radial_profile(log_spectrum(sine_image(4, axis=0)))
    assert np.allclose(a, b)


def test_dc_is_centred_after_fftshift():
    spec = log_spectrum(np.full((N, N), 0.5))
    assert np.unravel_index(np.argmax(spec), spec.shape) == (N // 2, N // 2)


def test_constant_image_has_zero_residual():
    gray = np.full((N, N), 0.37, dtype=np.float32)
    assert np.allclose(noise_residual(gray), 0)
    assert np.allclose(residual_features(gray), [0, 0, 0])


def test_single_spike_is_kept_in_residual():
    gray = np.zeros((N, N), dtype=np.float32)
    gray[10, 10] = 1.0                      # isolated bright pixel = "noise"
    res = noise_residual(gray)
    assert res[10, 10] == pytest.approx(1.0) and np.count_nonzero(res) == 1


def test_preprocess_flags():
    img = np.random.default_rng(0).integers(0, 256, (N, N, 3), dtype=np.uint8)
    g = preprocess(img)
    assert g.shape == (N, N) and g.dtype == np.float32 and 0 <= g.min() and g.max() <= 1
    assert preprocess(img, grayscale=False, normalize=False) is img
    assert preprocess(img, grayscale=True, normalize=False).dtype == np.uint8
    # pure red, green, blue map to the BT.601 weights (proves RGB, not BGR, order)
    rgb = np.zeros((1, 3, 3), dtype=np.uint8)
    rgb[0, 0, 0] = rgb[0, 1, 1] = rgb[0, 2, 2] = 255
    assert preprocess(rgb, normalize=False).ravel().tolist() == [76, 150, 29]


def test_texture_smooth_vs_noisy():
    rng = np.random.default_rng(1)
    smooth = np.tile(np.linspace(0, 1, N), (N, 1))
    noisy = rng.random((N, N))
    s, n = texture_features(smooth), texture_features(noisy)
    assert n[0] > s[0]        # contrast higher for noise
    assert s[1] > n[1]        # homogeneity higher for the smooth ramp
    assert np.isfinite(texture_features(np.full((N, N), 0.5))).all()   # flat image: no NaN


def test_feature_vector_shape_and_finite():
    img = np.random.default_rng(2).integers(0, 256, (N, N, 3), dtype=np.uint8)
    v = feature_vector(img)
    assert v.shape == (len(FEATURE_NAMES),) == (23,)
    assert v.dtype == np.float32 and np.isfinite(v).all()


def test_cache_refuses_test_split(tmp_path):
    with pytest.raises(PermissionError):
        build_cache("test", tmp_path)
    assert not any(tmp_path.iterdir())      # nothing was written
