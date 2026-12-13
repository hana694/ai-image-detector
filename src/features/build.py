"""Stage 3.6: one feature vector per image, and the train/val feature cache.

Vector layout (23 values, names in FEATURE_NAMES):
  16  radial FFT profile (low -> high frequency)       src/features/fft.py
   3  noise residual: mean, variance, kurtosis           src/features/residual.py
   4  GLCM: contrast, homogeneity, energy, correlation    src/features/texture.py

Cache (in the shared Drive folder, e.g. .../ai-image-detector-shared/cache/features/):
  {split}.npy         float32 (N, 23)  features, rows in .idx order
  {split}_labels.npy  int8    (N,)     0 = REAL, 1 = FAKE
  {split}_meta.json   feature names, N, SHA-256 of the .idx file used
The .idx hash ties a cache to the frozen split: load_cache refuses a cache built
from a different split.

TEST RULE: build_cache refuses split="test". Test features are computed in memory
only, inside the single Stage 8A run.

Run from the repo root (CPU runtime is fine):
    python -m src.features.build --cache-dir /content/drive/MyDrive/ai-image-detector-shared/cache/features
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.data import load_image
from src.features.fft import N_BINS, fft_features
from src.features.residual import FEATURE_NAMES as RES_NAMES, residual_features
from src.features.texture import FEATURE_NAMES as GLCM_NAMES, texture_features
from src.preprocess import preprocess
from src.split import SPLIT_DIR, load_split, sha256_file

FEATURE_NAMES = [f"fft_r{k:02d}" for k in range(N_BINS)] + RES_NAMES + GLCM_NAMES
CACHEABLE = ("train", "val")


def feature_vector(img_rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB image -> 23 float32 features (grayscale + [0,1] normalisation first, D2)."""
    gray = preprocess(img_rgb, grayscale=True, normalize=True)
    return np.concatenate([fft_features(gray), residual_features(gray), texture_features(gray)])


def build_cache(split: str, cache_dir: Path, root=None, log_every: int = 10_000) -> Path:
    """Compute features for every image of a train/val split and save them to cache_dir."""
    if split not in CACHEABLE:
        raise PermissionError(
            f"Refusing to cache split={split!r}. Only {CACHEABLE} may be cached; test features "
            "are computed in memory inside the single Stage 8A run.")
    items = load_split(split) if root is None else load_split(split, root=root)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    X = np.empty((len(items), len(FEATURE_NAMES)), dtype=np.float32)
    y = np.empty(len(items), dtype=np.int8)
    t0 = time.time()
    for i, (path, label) in enumerate(items):
        X[i] = feature_vector(load_image(path))
        y[i] = label
        if (i + 1) % log_every == 0:
            print(f"  {split}: {i + 1}/{len(items)} images, {time.time() - t0:.0f} s", flush=True)
    if not np.isfinite(X).all():
        raise ValueError(f"{split}: {int((~np.isfinite(X)).sum())} non-finite feature values")

    np.save(cache_dir / f"{split}.npy", X)
    np.save(cache_dir / f"{split}_labels.npy", y)
    meta = {"split": split, "n": len(items), "feature_names": FEATURE_NAMES,
            "idx_sha256": sha256_file(SPLIT_DIR / f"{split}.idx")}
    (cache_dir / f"{split}_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{split}: saved X {X.shape}, y {y.shape} (REAL {int((y == 0).sum())}, "
          f"FAKE {int((y == 1).sum())}) in {time.time() - t0:.0f} s -> {cache_dir}")
    return cache_dir / f"{split}.npy"


def load_cache(split: str, cache_dir: Path):
    """(X, y, feature_names) for train/val; refuses a cache that does not match the frozen split."""
    if split not in CACHEABLE:
        raise PermissionError("There is no test cache by design (Stage 8A computes test features in memory).")
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / f"{split}_meta.json").read_text())
    if meta["idx_sha256"] != sha256_file(SPLIT_DIR / f"{split}.idx"):
        raise ValueError(f"{split} cache was built from a different {split}.idx - rebuild it")
    return np.load(cache_dir / f"{split}.npy"), np.load(cache_dir / f"{split}_labels.npy"), meta["feature_names"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build train/val feature caches (never test).")
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--splits", nargs="+", default=list(CACHEABLE))
    args = ap.parse_args()
    for s in args.splits:
        build_cache(s, args.cache_dir)
