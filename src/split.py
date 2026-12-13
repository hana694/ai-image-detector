"""Stage 2: frozen train / validation / test index files.

- CIFAKE's own train set (100k) -> 90% train / 10% validation, stratified by class,
  fixed seed. CIFAKE's own test set (20k) is kept whole and untouched.
- Each .idx file has one line per image:  <relative path><TAB><label>
  e.g.  "train/REAL/1000 (2).jpg\t0". Paths are relative to the folder that holds
  train/ and test/, so the files work on any machine and are readable by eye.
  (Plain integer indices would silently point to different images if the file
  listing order ever changed; a path cannot.)
- Test files are only LISTED (names), never opened.

Run from the repo root:  python -m src.split
Writes data/splits/{train,val,test}.idx, prints their SHA-256, and writes the
hashes into README.md. The .idx files are committed to git; after that they never change.
"""
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.data import DATA_ROOT, find_split_dir, list_files

REPO = Path(__file__).resolve().parent.parent
SPLIT_DIR = REPO / "data" / "splits"
SPLIT_SEED = 42      # fixed forever; changing it = a different experiment
VAL_FRACTION = 0.10
SPLIT_NAMES = ("train", "val", "test")


def dataset_base(root: Path = DATA_ROOT) -> Path:
    """The folder that contains train/ and test/ (handles a wrapper folder inside the zip)."""
    return find_split_dir("train", root).parent


def stratified_split(labels: np.ndarray, val_fraction: float = VAL_FRACTION,
                     seed: int = SPLIT_SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Return (train_positions, val_positions) into `labels`, same class ratio in both.

    Stratified = we split each class separately, so validation is exactly 50/50
    real/fake like train. A plain random 10% could be e.g. 51/49 by chance.
    A dedicated Generator with a fixed seed makes the shuffle identical on every run.
    """
    rng = np.random.default_rng(seed)
    train_pos, val_pos = [], []
    for label in np.unique(labels):                      # sorted: 0 then 1
        pos = np.flatnonzero(labels == label)
        pos = rng.permutation(pos)
        n_val = int(round(len(pos) * val_fraction))
        val_pos.append(pos[:n_val])
        train_pos.append(pos[n_val:])
    return np.sort(np.concatenate(train_pos)), np.sort(np.concatenate(val_pos))


def make_splits(root: Path = DATA_ROOT) -> Dict[str, List[Tuple[str, int]]]:
    """{'train': [(relpath, label), ...], 'val': [...], 'test': [...]}"""
    base = dataset_base(root)
    train_items = list_files("train", root)            # sorted, deterministic order
    labels = np.array([label for _, label in train_items])
    tr, va = stratified_split(labels)
    rel = lambda items: [(p.relative_to(base).as_posix(), label) for p, label in items]
    return {
        "train": rel([train_items[i] for i in tr]),
        "val": rel([train_items[i] for i in va]),
        "test": rel(list_files("test", root)),          # names only, never opened
    }


def write_idx(splits: Dict[str, List[Tuple[str, int]]], out_dir: Path = SPLIT_DIR) -> Dict[str, str]:
    """Write the three .idx files; return {name: sha256}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in SPLIT_NAMES:
        path = out_dir / f"{name}.idx"
        # newline="\n" so Windows and Linux produce byte-identical files (same hash)
        with open(path, "w", newline="\n", encoding="utf-8") as f:
            for relpath, label in splits[name]:
                f.write(f"{relpath}\t{label}\n")
        hashes[name] = sha256_file(path)
    return hashes


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_idx(name: str, split_dir: Path = SPLIT_DIR) -> List[Tuple[str, int]]:
    """[(relpath, label), ...] from data/splits/<name>.idx"""
    items = []
    for line in (split_dir / f"{name}.idx").read_text(encoding="utf-8").splitlines():
        relpath, label = line.rsplit("\t", 1)
        items.append((relpath, int(label)))
    return items


def load_split(name: str, root: Path = DATA_ROOT, split_dir: Path = SPLIT_DIR) -> List[Tuple[Path, int]]:
    """[(absolute path, label), ...] for 'train', 'val' or 'test' - what later stages use.

    Returns paths only; opening test images is still guarded in src/data.py.
    """
    base = dataset_base(root)
    return [(base / relpath, label) for relpath, label in read_idx(name, split_dir)]


def update_readme(hashes: Dict[str, str], counts: Dict[str, int], readme: Path = REPO / "README.md") -> None:
    """Replace the '## Split hashes' section of README.md with a table of the hashes."""
    table = ["## Split hashes", "",
             f"Created by `python -m src.split` (seed {SPLIT_SEED}, {int(VAL_FRACTION * 100)}% validation, stratified).",
             "Verify with `sha256sum data/splits/*.idx`.", "",
             "| File | Images | SHA-256 |", "|---|---|---|"]
    table += [f"| data/splits/{n}.idx | {counts[n]} | `{hashes[n]}` |" for n in SPLIT_NAMES]
    section = "\n".join(table) + "\n"
    text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    if "## Split hashes" in text:
        # replace from the heading up to the next '## ' heading (or end of file)
        text = re.sub(r"## Split hashes\n.*?(?=\n## |\Z)", section.rstrip("\n"), text, flags=re.S)
        text = text.rstrip("\n") + "\n"
    else:
        text = text.rstrip("\n") + "\n\n" + section
    readme.write_text(text, encoding="utf-8")


def main(root: Path = DATA_ROOT) -> None:
    if all((SPLIT_DIR / f"{n}.idx").exists() for n in SPLIT_NAMES):
        raise SystemExit("data/splits/*.idx already exist. The split is frozen: do not regenerate it. "
                         "(Delete the files only if you are sure no result has been computed yet.)")
    splits = make_splits(root)
    hashes = write_idx(splits)
    counts = {n: len(splits[n]) for n in SPLIT_NAMES}
    for n in SPLIT_NAMES:
        real = sum(1 for _, label in splits[n] if label == 0)
        print(f"{n:5s} {counts[n]:>6d} images  (REAL {real}, FAKE {counts[n] - real})  sha256 {hashes[n]}")
    update_readme(hashes, counts)
    print("wrote", SPLIT_DIR, "and updated README.md")


if __name__ == "__main__":
    main()
