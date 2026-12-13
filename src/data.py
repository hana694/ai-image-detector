"""CIFAKE loader: (image, label, path) for the train and test splits.

Label convention for the WHOLE project:  0 = REAL (CIFAR-10),  1 = FAKE (Stable Diffusion).

Expected layout after the start cell unzips data/cifake.zip (checked, not assumed):
    /content/data/cifake/<maybe one wrapper folder>/train/{REAL,FAKE}/*.jpg
    /content/data/cifake/<maybe one wrapper folder>/test/{REAL,FAKE}/*.jpg

Test-set rule (guide, "Hard constraints"): before Stage 8A test images are never
opened. So this module can LIST and COUNT test files (paths only), but loading test
pixels raises an error unless the caller passes allow_test=True - only Stage 8A does.
"""
from pathlib import Path
from typing import Iterator, List, Tuple

import numpy as np
from PIL import Image

DATA_ROOT = Path("/content/data/cifake")
SPLITS = ("train", "test")
CLASSES = {"REAL": 0, "FAKE": 1}          # folder name -> label
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_split_dir(split: str, root: Path = DATA_ROOT) -> Path:
    """Return the folder of a split, matching its name case-insensitively.

    Searches at most two levels deep, because a Kaggle zip sometimes adds one
    wrapper folder. Fails loudly instead of guessing if the split is missing or ambiguous.
    """
    root = Path(root)
    hits = [p for p in list(root.glob("*")) + list(root.glob("*/*"))
            if p.is_dir() and p.name.lower() == split.lower()]
    if len(hits) != 1:
        raise FileNotFoundError(
            f"Expected exactly one '{split}' folder under {root}, found {len(hits)}: {hits}. "
            "Print the directory tree (notebook cell 1.1b) and fix DATA_ROOT.")
    return hits[0]


def find_class_dir(split_dir: Path, class_name: str) -> Path:
    """Return split_dir/REAL or split_dir/FAKE, case-insensitively."""
    hits = [p for p in split_dir.iterdir() if p.is_dir() and p.name.upper() == class_name]
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one '{class_name}' folder in {split_dir}, found {hits}")
    return hits[0]


def list_files(split: str, root: Path = DATA_ROOT) -> List[Tuple[Path, int]]:
    """All (path, label) pairs of a split, sorted so the order is identical on every machine.

    Only directory entries are read - no image is opened - so this is allowed on test.
    Sorting matters: Stage 2 stores split indices into THIS list, so its order must be fixed.
    """
    split_dir = find_split_dir(split, root)
    items = []
    for class_name, label in CLASSES.items():
        class_dir = find_class_dir(split_dir, class_name)
        files = sorted(p for p in class_dir.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        items += [(p, label) for p in files]
    return items


def count_files(split: str, root: Path = DATA_ROOT) -> dict:
    """{'REAL': n, 'FAKE': n} for a split, from file names only."""
    counts = {name: 0 for name in CLASSES}
    inv = {v: k for k, v in CLASSES.items()}
    for _, label in list_files(split, root):
        counts[inv[label]] += 1
    return counts


def load_image(path: Path) -> np.ndarray:
    """Read one file as an RGB uint8 array of shape (H, W, 3); CIFAKE gives (32, 32, 3)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _check_allowed(split: str, allow_test: bool) -> None:
    # "val" is a part of CIFAKE's train folder (Stage 2), so it is allowed like train
    if split not in SPLITS + ("val",):
        raise ValueError(f"split must be one of {SPLITS + ('val',)}, got {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError(
            "Test images may only be opened in Stage 8A (single official test run). "
            "Use list_files()/count_files() for paths and counts.")


def iter_split(split: str, root: Path = DATA_ROOT,
               allow_test: bool = False) -> Iterator[Tuple[np.ndarray, int, Path]]:
    """Yield (image, label, path) one at a time - lazy, so 100k images never sit in RAM at once."""
    _check_allowed(split, allow_test)
    for path, label in list_files(split, root):
        yield load_image(path), label, path


def load_items(items: List[Tuple[Path, int]], split: str,
               allow_test: bool = False) -> List[Tuple[np.ndarray, int, Path]]:
    """Load a chosen subset, e.g. a random sample of list_files('train') for plots."""
    _check_allowed(split, allow_test)
    return [(load_image(p), label, p) for p, label in items]
