"""Stage 3.1: preprocessing shared by every feature extractor.

Two independent switches (flags), so an ablation can turn either one off:
  grayscale  - RGB -> one luminance channel. DECIDED (D2): FFT features use grayscale.
  normalize  - uint8 0..255 -> float32 0..1, so every later number has the same scale
               regardless of how the image was stored.
"""
import cv2
import numpy as np


def preprocess(img: np.ndarray, grayscale: bool = True, normalize: bool = True) -> np.ndarray:
    """img: uint8 array (H, W, 3) in RGB order, as returned by src.data.load_image.

    Returns (H, W) if grayscale else (H, W, 3); float32 in [0, 1] if normalize else uint8.
    """
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected uint8 RGB (H, W, 3), got {img.dtype} {img.shape}")
    out = img
    if grayscale:
        # Luminance Y = 0.299 R + 0.587 G + 0.114 B (ITU-R BT.601), the same weights the
        # JPEG encoder used. Careful: our arrays are RGB (Pillow), not OpenCV's usual BGR.
        out = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    if normalize:
        out = out.astype(np.float32) / 255.0
    return out
