"""Stage 6.1: image degradations ("attacks") for the robustness test.

Every attack takes uint8 RGB images (N, 32, 32, 3) and returns NEW uint8 images of the
same shape. Detectors then recompute their features from the degraded pixels (Stage 6.2);
cached clean features are never reused.

  jpeg      quality 100 / 95 / 90 / 75 / 50   in-memory re-encode with Pillow, 4:2:0 chroma
                                              (same settings family as the CIFAKE files, Stage 1.5)
  resize    x0.5 (32->16->32), x0.75 (32->24->32)   down: area averaging, up: bilinear (OpenCV)
  blur      Gaussian sigma 0.5 / 1.0 pixels   OpenCV, kernel size from sigma, reflected border
  noise     Gaussian sigma 2 / 5 grey levels  (0-255 scale), fixed seed -> identical every run

Quality 100 is not in the guide's list; it is added for the 6.3 sanity check
(re-encoding at Q100 should leave accuracy almost unchanged).
NOTE: the clean CIFAKE images are ALREADY JPEG quality 75 (Stage 1.5). Re-encoding is a
SECOND compression, so Q95/Q90 are expected to change little; Q50 is the first level
harsher than the original.
"""
import io
from typing import Callable, List, NamedTuple

import cv2
import numpy as np
from PIL import Image

NOISE_SEED = 1234


def _check(images: np.ndarray) -> np.ndarray:
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected uint8 (N, H, W, 3), got {images.dtype} {images.shape}")
    return images


def identity(images: np.ndarray) -> np.ndarray:
    """No change (a copy). Used for the 'clean' row and the exact-equality sanity test."""
    return _check(images).copy()


def jpeg(images: np.ndarray, quality: int) -> np.ndarray:
    """Re-encode every image as JPEG at `quality` (in memory, no files) and decode again."""
    images = _check(images)
    out = np.empty_like(images)
    for i, img in enumerate(images):
        buf = io.BytesIO()
        Image.fromarray(img, "RGB").save(buf, format="JPEG", quality=int(quality), subsampling=2)
        buf.seek(0)
        out[i] = np.asarray(Image.open(buf).convert("RGB"))
    return out


def resize(images: np.ndarray, scale: float) -> np.ndarray:
    """Down-sample by `scale` (area averaging, like a camera/website shrinking a photo),
    then up-sample back to the original size (bilinear). Fine detail above the small
    size's Nyquist frequency is lost for good."""
    images = _check(images)
    h, w = images.shape[1:3]
    small = (max(1, round(w * scale)), max(1, round(h * scale)))        # cv2 wants (width, height)
    out = np.empty_like(images)
    for i, img in enumerate(images):
        down = cv2.resize(img, small, interpolation=cv2.INTER_AREA)
        out[i] = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)
    return out


def blur(images: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian low-pass filter with standard deviation `sigma` pixels."""
    images = _check(images)
    out = np.empty_like(images)
    for i, img in enumerate(images):
        out[i] = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
    return out


def gaussian_noise(images: np.ndarray, sigma: float, seed: int = NOISE_SEED) -> np.ndarray:
    """Add zero-mean Gaussian noise (std `sigma` grey levels), round, clip to 0-255.
    The fixed seed makes the noise identical on every run."""
    images = _check(images)
    rng = np.random.default_rng(seed)
    noisy = images.astype(np.float32) + rng.normal(0.0, sigma, size=images.shape).astype(np.float32)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


class Attack(NamedTuple):
    name: str          # unique id used in CSVs, e.g. "jpeg_q50"
    family: str        # clean / jpeg / resize / blur / noise
    level: str         # the parameter as text, e.g. "50", "0.5"
    apply: Callable[[np.ndarray], np.ndarray]


def all_attacks() -> List[Attack]:
    """The full list run by Stage 6.2, in plotting order (mildest first within a family)."""
    attacks = [Attack("clean", "clean", "-", identity)]
    for q in (100, 95, 90, 75, 50):
        attacks.append(Attack(f"jpeg_q{q}", "jpeg", str(q), lambda x, q=q: jpeg(x, q)))
    for s in (0.75, 0.5):
        attacks.append(Attack(f"resize_x{s}", "resize", str(s), lambda x, s=s: resize(x, s)))
    for s in (0.5, 1.0):
        attacks.append(Attack(f"blur_s{s}", "blur", str(s), lambda x, s=s: blur(x, s)))
    for s in (2, 5):
        attacks.append(Attack(f"noise_s{s}", "noise", str(s), lambda x, s=s: gaussian_noise(x, s)))
    return attacks


def _luma(images: np.ndarray) -> np.ndarray:
    """BT.601 luma (the same weights as preprocess's grayscale), float64, 0-255."""
    return images.astype(np.float64) @ np.array([0.299, 0.587, 0.114])


def psnr(clean: np.ndarray, degraded: np.ndarray, luma: bool = False) -> float:
    """Peak signal-to-noise ratio in dB over a whole image set (inf = identical).
    Puts the attacks on one 'how much did the pixels change' scale.
    luma=True measures only brightness (what the grayscale DIP features see); RGB PSNR
    also counts colour changes, e.g. JPEG's 4:2:0 chroma subsampling, which changes
    colour noticeably even at quality 100 but leaves brightness almost untouched."""
    a, b = (_luma(clean), _luma(degraded)) if luma else (clean.astype(np.float64), degraded.astype(np.float64))
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))
