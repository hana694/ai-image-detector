"""Stage 3.2-3.3: Fourier spectrum features.

Why: generators (here Stable Diffusion) up-sample images inside the network and
leave periodic traces or missing high-frequency energy. Those show up in the
frequency domain even when they are invisible in the pixels.
"""
import numpy as np

N_BINS = 16  # a 32x32 image has frequencies 0..16 cycles per image along each axis


def log_spectrum(gray: np.ndarray) -> np.ndarray:
    """Centred log-magnitude spectrum, same shape as the image.

    - fft2: complex coefficients; |F| = how much of each 2-D frequency the image contains.
    - fftshift: moves frequency (0, 0) (the DC term = mean brightness) from the corner to
      the centre, so distance from the centre = frequency. Without it the radial
      average below would be meaningless.
    - log(1 + |F|): |F| spans many orders of magnitude and DC dominates; the log
      compresses that range so mid and high frequencies become visible. 1 + avoids log(0).
    """
    F = np.fft.fftshift(np.fft.fft2(gray))
    return np.log1p(np.abs(F))


def radial_profile(spectrum: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Azimuthal (ring) average of a centred spectrum -> n_bins values, low to high frequency.

    Bin k averages all coefficients whose distance r from the centre satisfies k <= r < k+1.
    Rings with r >= n_bins only exist in the corners (diagonal frequencies) and are not
    complete circles, so they are left out; every bin is therefore a full ring.
    Averaging over the angle makes the feature independent of edge orientation, which
    depends on image content, not on the generator.
    """
    h, w = spectrum.shape
    cy, cx = h // 2, w // 2               # after fftshift, DC sits at (h//2, w//2)
    y, x = np.indices((h, w))
    r = np.floor(np.hypot(y - cy, x - cx)).astype(int)
    inside = r < n_bins
    sums = np.bincount(r[inside], weights=spectrum[inside], minlength=n_bins)
    counts = np.bincount(r[inside], minlength=n_bins)
    return (sums / counts).astype(np.float32)


def fft_features(gray: np.ndarray) -> np.ndarray:
    """16 values: radial profile of the log spectrum of a grayscale float image."""
    return radial_profile(log_spectrum(gray))
