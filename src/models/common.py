"""Stage 5A helpers shared by the baseline and the SVM.

- The fixed 20k stratified TRAIN subsample both models are fitted on (D3).
- Loading raw pixels for a list of images.
- Saving/loading fitted models with joblib, with SHA-256 checksums.

Only plain scikit-learn objects are saved (Pipelines of StandardScaler + model). Our own
code (flattening pixels, feature extraction) is NOT pickled; the Detector wrappers rebuild
it on load. That way a model saved from the notebook loads in src/ code and vice versa.
"""
import hashlib
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np

from src.data import load_image

SUBSAMPLE_N = 20_000     # D3: SVM (and baseline) trained on a fixed 20k subsample of train
SUBSAMPLE_SEED = 42      # fixed forever, like the split seed


def stratified_subsample(y: np.ndarray, n: int = SUBSAMPLE_N, seed: int = SUBSAMPLE_SEED) -> np.ndarray:
    """Sorted row indices of a class-balanced random subsample: n/2 REAL + n/2 FAKE.
    Same y + same seed -> same indices on every machine."""
    y = np.asarray(y)
    if n % 2:
        raise ValueError("n must be even (half REAL, half FAKE)")
    rng = np.random.default_rng(seed)
    parts = []
    for label in (0, 1):
        rows = np.flatnonzero(y == label)
        if len(rows) < n // 2:
            raise ValueError(f"only {len(rows)} images with label {label}, need {n // 2}")
        parts.append(rng.choice(rows, size=n // 2, replace=False))
    return np.sort(np.concatenate(parts))


def load_images(items: List[Tuple[Path, int]], log_every: int = 10_000, allow_test: bool = False) -> np.ndarray:
    """uint8 array (N, 32, 32, 3) for a list of (path, label) from a train/val split.
    TEST RULE: refuses any file inside the dataset's test/ folder unless allow_test=True
    (only the single Stage 8A run passes it), like src/data.py does for its own loaders."""
    if not allow_test:
        test_files = [p for p, _ in items if Path(p).parent.parent.name == "test"]   # <base>/test/<CLASS>/<file>
        if test_files:
            raise PermissionError(f"{len(test_files)} test images requested; test pixels may only be opened "
                                  "in Stage 8A (allow_test=True).")
    out = np.empty((len(items), 32, 32, 3), dtype=np.uint8)
    for i, (path, _) in enumerate(items):
        out[i] = load_image(path)
        if (i + 1) % log_every == 0:
            print(f"  loaded {i + 1}/{len(items)} images", flush=True)
    return out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model(model, path: Path) -> str:
    """joblib.dump + return the file's SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return sha256_of(path)


def update_sha256sums(weights_dir: Path, hashes: dict) -> None:
    """Add/replace lines "<sha256>  <file>" in weights/SHA256SUMS.txt, keeping other files'
    lines (e.g. the CNN checkpoints Habiba adds later)."""
    sums = Path(weights_dir) / "SHA256SUMS.txt"
    lines = {}
    if sums.exists():
        for ln in sums.read_text().splitlines():
            if ln.strip():
                h, name = ln.split(None, 1)
                lines[name.strip()] = h
    lines.update(hashes)
    sums.write_text("".join(f"{h}  {name}\n" for name, h in sorted(lines.items())))


def load_model(path: Path, expected_sha256: str = None):
    """joblib.load, refusing a file whose SHA-256 differs from the recorded one."""
    path = Path(path)
    if expected_sha256 is not None and sha256_of(path) != expected_sha256:
        raise ValueError(f"{path.name}: SHA-256 does not match the recorded value")
    return joblib.load(path)
