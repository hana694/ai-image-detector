"""Stage 3.4: noise residual features.

residual = image - median_filter_3x3(image)
The median filter keeps edges and smooth regions and removes fine pixel-level
noise, so the residual is (mostly) that noise. Camera photos carry sensor and
demosaicing noise; generated images tend to have a different, often smoother,
noise pattern. We describe the residual's distribution with 3 numbers.
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import kurtosis

FEATURE_NAMES = ["res_mean", "res_var", "res_kurtosis"]


def noise_residual(gray: np.ndarray) -> np.ndarray:
    """gray: float image (H, W). mode='reflect' mirrors the border so edge pixels
    get a sensible median instead of being compared with zeros."""
    return gray - median_filter(gray, size=3, mode="reflect")


def residual_features(gray: np.ndarray) -> np.ndarray:
    """[mean, variance, kurtosis] of the residual.

    kurtosis (Fisher definition: normal distribution = 0) measures heavy tails:
    a few strong outliers on a mostly flat residual give high kurtosis.
    A constant residual has zero variance and undefined kurtosis; we return 0 there.
    """
    res = noise_residual(gray).ravel()
    var = res.var()
    kurt = kurtosis(res, fisher=True, bias=True) if var > 1e-12 else 0.0
    return np.array([res.mean(), var, kurt], dtype=np.float32)
