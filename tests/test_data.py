"""Stage 1 tests on a tiny synthetic CIFAKE-shaped folder (no real data needed).

Run: pytest tests/test_data.py -q
"""
import numpy as np
import pytest
from PIL import Image

from src import data
from src.format_check import estimate_quality
from src.seeds import fingerprint


@pytest.fixture
def fake_cifake(tmp_path):
    """Builds wrapper/train/{REAL,FAKE} and wrapper/test/{REAL,FAKE} with 3 JPEGs each."""
    rng = np.random.default_rng(0)
    for split in ("train", "test"):
        for cls in ("REAL", "FAKE"):
            d = tmp_path / "wrapper" / split / cls
            d.mkdir(parents=True)
            for i in range(3):
                arr = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
                Image.fromarray(arr).save(d / f"{i}.jpg", quality=90)
    return tmp_path


def test_labels_and_order(fake_cifake):
    items = data.list_files("train", fake_cifake)
    assert len(items) == 6
    assert [lbl for _, lbl in items] == [0, 0, 0, 1, 1, 1]          # REAL=0 first, then FAKE=1
    assert all(p.parent.name == ("REAL" if l == 0 else "FAKE") for p, l in items)
    assert items == data.list_files("train", fake_cifake)            # deterministic order


def test_loader_returns_uint8_rgb(fake_cifake):
    img, label, path = next(data.iter_split("train", fake_cifake))
    assert img.shape == (32, 32, 3) and img.dtype == np.uint8
    assert label == 0 and path.suffix == ".jpg"


def test_test_images_are_locked(fake_cifake):
    assert data.count_files("test", fake_cifake) == {"REAL": 3, "FAKE": 3}  # counting is allowed
    with pytest.raises(PermissionError):
        next(data.iter_split("test", fake_cifake))                         # opening is not


@pytest.mark.parametrize("q", [50, 75, 90, 95])
def test_quality_estimate_recovers_known_quality(tmp_path, q):
    arr = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    Image.fromarray(arr).save(tmp_path / "x.jpg", quality=q)
    with Image.open(tmp_path / "x.jpg") as im:
        assert estimate_quality(im.quantization[0]) == (q, True)


def test_seed_fingerprint_is_repeatable():
    assert fingerprint(42) == fingerprint(42)
