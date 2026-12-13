"""Stage 2 tests.

Part A (always runs): the split function on synthetic labels.
Part B (runs once data/splits/*.idx exist): the REAL frozen split files -
no image in two splits, correct sizes and class balance, hashes match README.md.

Run: pytest tests/test_split.py -q
"""
import re

import numpy as np
import pytest

from src.split import REPO, SPLIT_DIR, SPLIT_NAMES, read_idx, sha256_file, stratified_split

# ---------- Part A: the algorithm ----------

LABELS = np.array([0] * 500 + [1] * 500)


def test_split_is_disjoint_and_complete():
    tr, va = stratified_split(LABELS)
    assert len(set(tr) & set(va)) == 0                   # no position in both
    assert sorted(np.concatenate([tr, va])) == list(range(len(LABELS)))  # nothing lost


def test_split_is_stratified():
    tr, va = stratified_split(LABELS)
    assert len(va) == 100
    assert (LABELS[va] == 0).sum() == 50 and (LABELS[va] == 1).sum() == 50


def test_split_is_reproducible_and_seed_dependent():
    a, b = stratified_split(LABELS, seed=42), stratified_split(LABELS, seed=42)
    assert np.array_equal(a[1], b[1])                    # same seed -> same split
    assert not np.array_equal(a[1], stratified_split(LABELS, seed=7)[1])


# ---------- Part B: the real frozen files ----------

have_files = all((SPLIT_DIR / f"{n}.idx").exists() for n in SPLIT_NAMES)
real = pytest.mark.skipif(not have_files, reason="data/splits/*.idx not created yet")


@real
def test_no_image_in_two_splits():
    sets = {n: {p for p, _ in read_idx(n)} for n in SPLIT_NAMES}
    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1:]:
            assert not (sets[a] & sets[b]), f"{a} and {b} share images"
    for n in SPLIT_NAMES:
        assert len(sets[n]) == len(read_idx(n)), f"duplicate line inside {n}.idx"


@real
def test_sizes_and_balance():
    expected = {"train": (45_000, 45_000), "val": (5_000, 5_000), "test": (10_000, 10_000)}
    for n, (n_real, n_fake) in expected.items():
        labels = [label for _, label in read_idx(n)]
        assert (labels.count(0), labels.count(1)) == (n_real, n_fake), n


@real
def test_train_val_come_from_cifake_train_and_test_from_test():
    for n in ("train", "val"):
        assert all(p.lower().startswith("train/") for p, _ in read_idx(n))
    assert all(p.lower().startswith("test/") for p, _ in read_idx("test"))


@real
def test_labels_match_folders():
    for n in SPLIT_NAMES:
        for p, label in read_idx(n):
            assert p.split("/")[1].upper() == ("REAL" if label == 0 else "FAKE")


@real
def test_hashes_match_readme():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for n in SPLIT_NAMES:
        m = re.search(rf"data/splits/{n}\.idx \| \d+ \| `([0-9a-f]{{64}})`", readme)
        assert m, f"no hash for {n}.idx in README.md"
        assert m.group(1) == sha256_file(SPLIT_DIR / f"{n}.idx"), f"{n}.idx changed after freezing"
