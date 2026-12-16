"""Stage 8B tests: failure analysis reads only the saved 8A files (synthetic run, CPU).

Run: pytest tests/test_failures.py -q
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

import src.analysis.failures as fl
import src.eval.test_run as tr
import src.features.build as fb
from src.models.baseline import make_baseline, pixels_to_vectors
from src.models.classical import images_to_features, make_svm
from src.models.cnn import CifakeCNN, save_cnn
from src.models.common import load_images, save_model, sha256_of
from src.models.train import BASELINE_FILE, SVM_FILE
from src.split import load_split, make_splits, sha256_file, write_idx
from tests.test_test_run import _img


@pytest.fixture()
def done_8a(tmp_path, monkeypatch):
    """A finished synthetic Stage 8A run (20 test images per class, 2 per category) + train cache."""
    rng = np.random.default_rng(1)
    root = tmp_path / "cifake"
    for split, n in (("train", 40), ("test", 40)):
        for cls, fake in (("REAL", False), ("FAKE", True)):
            d = root / split / cls
            d.mkdir(parents=True)
            for i in range(n // 2):
                k = i % 10 + 1
                name = f"{i:04d}.png" if k == 1 else f"{i:04d} ({k}).png"
                Image.fromarray(_img(rng, fake)).save(d / name)
    split_dir = tmp_path / "splits"
    write_idx(make_splits(root), split_dir)
    readme = tmp_path / "README.md"
    readme.write_text("".join(f"| data/splits/{s}.idx | 1 | `{sha256_file(split_dir / f'{s}.idx')}` |\n" for s in ("train", "val", "test")))
    items = load_split("train", root=root, split_dir=split_dir)
    X = load_images(items)
    y = np.array([l for _, l in items])
    weights, res, out, drive, cache = (tmp_path / d for d in ("weights", "res", "out", "drive", "cache"))
    for d in (weights, res, cache):
        d.mkdir()
    F = images_to_features(X)
    np.save(cache / "train.npy", F); np.save(cache / "train_labels.npy", y)
    (cache / "train_meta.json").write_text(json.dumps({"idx_sha256": sha256_file(split_dir / "train.idx"), "feature_names": fb.FEATURE_NAMES}))
    monkeypatch.setattr(fb, "SPLIT_DIR", split_dir)
    base = make_baseline(1.0).fit(pixels_to_vectors(X), y)
    svm = make_svm(10.0, 0.05, probability=True).fit(F, y)
    (res / "stage5a_models.json").write_text(json.dumps({
        "baseline": {"file": BASELINE_FILE, "sha256": save_model(base, weights / BASELINE_FILE)},
        "svm": {"file": SVM_FILE, "sha256": save_model(svm, weights / SVM_FILE)}}))
    seeds = {}
    for s in (0, 1, 2):
        torch.manual_seed(s)
        save_cnn(CifakeCNN(), weights / f"cnn_seed{s}.pt", seed=s)
        seeds[str(s)] = {"file": f"cnn_seed{s}.pt", "sha256": sha256_of(weights / f"cnn_seed{s}.pt")}
    (res / "cnn_models.json").write_text(json.dumps({"seeds": seeds, "reference_seed": 0}))
    (res / "val_results.csv").write_text("model,split,n,accuracy\n" + "".join(f"{m},val,4,0.5\n" for m in tr.MAIN_MODELS))
    (res / "cnn_val.csv").write_text("model,accuracy\n" + "".join(f"cnn_seed{s},0.5\n" for s in (0, 1, 2)))
    monkeypatch.setattr(tr, "N_TEST", 40)
    monkeypatch.setattr(tr, "N_CORRECT_GRADCAM", 2)
    tr.main(split="test", weights_dir=weights, results_dir=out, drive_dir=drive, staging=tmp_path / "stage", root=root,
            require_gpu=False, val_results_dir=res, check_git=False, split_dir=split_dir, readme=readme, log=lambda m: None)
    (out / "train_subsample_20k.idx").write_text("".join(f"{p.relative_to(root).as_posix()}\t{l}\n" for p, l in items))
    (out / "feature_ablation.csv").write_text("group,val_accuracy\nfft_only,0.78\nall,0.88\n")
    return dict(results_dir=out, drive_dir=drive, cache_dir=cache, root=root, split_dir=split_dir, log=lambda m: None)


def test_failure_analysis_end_to_end(done_8a):
    g, summary = fl.main(**done_8a)
    out = done_8a["results_dir"]
    for f in ["errors.md", "error_by_category.csv", "degraded_errors.csv", "error_groups.csv", "fig_baseline_weights.png",
              "fig_error_by_category.png"] + [f"fig_errors_{m}_{t}.png" for m in ("baseline", "svm", "cnn")
                                             for t in ("fake_called_real", "real_called_fake")]:
        assert (out / f).exists(), f
    preds = fl.load_predictions(out)
    clean = preds[preds["attack"] == "clean"]
    for m in fl.MODELS:                                   # every clean error is in exactly one group
        n_err = int(clean[clean["model"] == m]["wrong"].sum())
        s = g[g["model"] == m]
        assert len(s) == n_err and s["group"].isin(fl.GROUPS).all()
    cat = pd.read_csv(out / "error_by_category.csv")
    assert set(cat["category"]) == set(fl.CATEGORY_NAMES)
    allrows = cat[cat["class"] == "all"]
    assert allrows.groupby("model")["n"].sum().eq(40).all()
    for m in fl.MODELS:                                   # category errors add up to the clean errors
        assert allrows[allrows["model"] == m]["errors"].sum() == int(clean[clean["model"] == m]["wrong"].sum())
    deg = pd.read_csv(out / "degraded_errors.csv")
    assert len(deg) == 3 * 12
    md = (out / "errors.md").read_text()
    assert "Genuine weakness or noisy label" in md and "Cause groups" in md


def test_refuses_changed_8a_file(done_8a):
    p = done_8a["results_dir"] / "test_results.csv"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(RuntimeError, match="differs from the Stage 8A hash"):
        fl.main(**done_8a)


def test_category_of_and_wilson():
    assert fl.category_of("test/REAL/0000 (10).jpg") == 9
    assert fl.category_of("test/FAKE/0 (2).jpg") == 1
    assert fl.category_of("test/FAKE/0.jpg") == 0
    with pytest.raises(ValueError):
        fl.category_of("x (11).jpg")
    lo, hi = fl.wilson(10, 100)
    assert lo < 0.10 < hi and 0 <= lo and hi <= 1
