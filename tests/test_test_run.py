"""Stage 8A tests: the single test run end to end on a tiny synthetic dataset (CPU, no real data),
plus its guards: run once (lock), interrupted-run leftovers, freeze (clean git tree), all models
loaded, and that every saved file can be read back and agrees with the scores.

Run: pytest tests/test_test_run.py -q
"""
import csv
import gzip
import json
import subprocess

import numpy as np
import pytest
import torch
from PIL import Image

import src.eval.test_run as tr
from src.eval.test_report import verdict
from src.models.baseline import make_baseline, pixels_to_vectors
from src.models.classical import images_to_features, make_svm
from src.models.cnn import CifakeCNN, save_cnn
from src.models.common import save_model, sha256_of
from src.models.train import BASELINE_FILE, SVM_FILE
from src.split import make_splits, sha256_file, write_idx

N_TRAIN, N_TEST = 40, 24          # per split, half REAL half FAKE


def _img(rng, fake):
    """REAL = smooth blobs, FAKE = smooth + fine high-frequency noise (so the models learn something)."""
    base = rng.integers(60, 200, size=(4, 4, 3)).astype(np.float32)
    im = np.kron(base, np.ones((8, 8, 1)))
    if fake:
        im = im + rng.normal(0, 25, size=im.shape)
    return np.clip(im, 0, 255).astype(np.uint8)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    root = tmp_path / "cifake"
    for split, n in (("train", N_TRAIN), ("test", N_TEST)):
        for cls, fake in (("REAL", False), ("FAKE", True)):
            d = root / split / cls
            d.mkdir(parents=True)
            for i in range(n // 2):
                Image.fromarray(_img(rng, fake)).save(d / f"{i:04d}.png")
    split_dir = tmp_path / "splits"
    hashes = write_idx(make_splits(root), split_dir)
    readme = tmp_path / "README.md"
    readme.write_text("## Split hashes\n\n| File | Images | SHA-256 |\n|---|---|---|\n" + "".join(
        f"| data/splits/{s}.idx | 1 | `{sha256_file(split_dir / f'{s}.idx')}` |\n" for s in ("train", "val", "test")))
    # models trained on the synthetic train split
    from src.split import load_split
    from src.models.common import load_images
    tr_items = load_split("train", root=root, split_dir=split_dir)
    X = load_images(tr_items)
    y = np.array([l for _, l in tr_items])
    weights, res = tmp_path / "weights", tmp_path / "results"
    weights.mkdir(); res.mkdir()
    base = make_baseline(1.0).fit(pixels_to_vectors(X), y)
    svm = make_svm(10.0, 0.05, probability=True).fit(images_to_features(X), y)
    s5a = {"baseline": {"file": BASELINE_FILE, "sha256": save_model(base, weights / BASELINE_FILE)},
           "svm": {"file": SVM_FILE, "sha256": save_model(svm, weights / SVM_FILE)}}
    (res / "stage5a_models.json").write_text(json.dumps(s5a))
    seeds = {}
    for s in (0, 1, 2):
        torch.manual_seed(s)
        save_cnn(CifakeCNN(), weights / f"cnn_seed{s}.pt", seed=s)
        seeds[str(s)] = {"file": f"cnn_seed{s}.pt", "sha256": sha256_of(weights / f"cnn_seed{s}.pt")}
    (res / "cnn_models.json").write_text(json.dumps({"seeds": seeds, "reference_seed": 1}))
    (res / "val_results.csv").write_text("model,split,n,accuracy\n" + "".join(
        f"{m},val,4,0.5\n" for m in tr.MAIN_MODELS))
    (res / "cnn_val.csv").write_text("model,accuracy\n" + "".join(f"cnn_seed{s},0.5\n" for s in (0, 1, 2)))
    monkeypatch.setattr(tr, "N_TEST", N_TEST)
    monkeypatch.setattr(tr, "N_CORRECT_GRADCAM", 2)
    kw = dict(weights_dir=weights, results_dir=tmp_path / "out", drive_dir=tmp_path / "drive", staging=tmp_path / "stage",
              root=root, require_gpu=False, val_results_dir=res, check_git=False, split_dir=split_dir, readme=readme,
              log=lambda m: None)
    return kw, tmp_path


def test_official_run_writes_everything_and_locks(env):
    kw, tmp = env
    rows = tr.main(split="test", **kw)
    out, drive = kw["results_dir"], kw["drive_dir"]
    for f in tr.RESULT_FILES + [tr.SUMS, tr.LOCK]:
        assert (out / f).exists(), f
    for f in tr.DRIVE_FILES + [tr.SUMS]:
        assert (drive / f).exists(), f
    assert not kw["staging"].exists()
    # every hash in the list matches its file
    for ln in (out / tr.SUMS).read_text().splitlines():
        h, label = ln.split(None, 1)
        p = (out if label.startswith("results/") else drive) / label.split("/", 1)[1]
        assert sha256_of(p) == h, label
    lock = json.loads((out / tr.LOCK).read_text())
    assert lock["sums_sha256"] == sha256_of(out / tr.SUMS)
    # rows: 5 scored models + cnn_reference/mean/std, clean + 11 attacks = 12 conditions
    models = {r["model"] for r in rows}
    assert models == {"baseline_logreg_pixels", "svm_rbf_dip_features", "cnn_seed0", "cnn_seed1", "cnn_seed2",
                      "cnn_reference", "cnn_mean", "cnn_std"}
    assert len(rows) == 8 * 12 and all(r["split"] == "test" for r in rows)
    ref = {r["attack"]: r["accuracy"] for r in rows if r["model"] == "cnn_reference"}
    assert ref == {r["attack"]: r["accuracy"] for r in rows if r["model"] == "cnn_seed1"}   # reference_seed = 1
    for atk in ("clean", "jpeg_q50"):
        seeds = [r["accuracy"] for r in rows if r["attack"] == atk and r["model"].startswith("cnn_seed")]
        mean = next(r for r in rows if r["attack"] == atk and r["model"] == "cnn_mean")
        assert mean["accuracy"] == pytest.approx(np.mean(seeds))
    with open(out / "test_results.csv", newline="") as f:
        assert {r["model"] for r in csv.DictReader(f)} == models
    # per-image predictions agree with the CSV metrics
    preds = tr.read_predictions(out / "test_predictions.csv.gz")
    assert len(preds) == 5 * 12
    idx, lab, p = preds[("svm_rbf_dip_features", "clean")]
    assert list(idx) == list(range(N_TEST)) and lab.sum() == N_TEST // 2
    acc = next(r["accuracy"] for r in rows if r["model"] == "svm_rbf_dip_features" and r["attack"] == "clean")
    assert ((p >= 0.5).astype(int) == lab).mean() == pytest.approx(acc)
    # Grad-CAM bundle: all reference-CNN errors + the correct ones; P(fake) matches the predictions file
    g = np.load(drive / "gradcam_test.npz")
    _, lab1, p1 = preds[("cnn_seed1", "clean")]
    wrong = np.flatnonzero((p1 >= 0.5).astype(int) != lab1)
    assert set(wrong) <= set(g["idx"]) and g["cam_predicted"].shape == (len(g["idx"]), 32, 32)
    np.testing.assert_allclose(g["p_fake"], p1[g["idx"]], atol=1e-5)
    # explanation bundle: images misclassified by any main model; contribution map reproduces the baseline
    e = np.load(drive / "test_explain.npz")
    _, _, pb = preds[("baseline_logreg_pixels", "clean")]
    any_wrong = set()
    for m in ("baseline_logreg_pixels", "svm_rbf_dip_features", "cnn_seed1"):
        _, l_, p_ = preds[(m, "clean")]
        any_wrong |= set(np.flatnonzero((p_ >= 0.5).astype(int) != l_))
    assert set(e["idx"]) == any_wrong
    if len(e["idx"]):
        logit = e["baseline_contribution"].astype(np.float64).reshape(len(e["idx"]), -1).sum(1) + float(e["baseline_intercept"])
        np.testing.assert_allclose(1 / (1 + np.exp(-logit)), pb[e["idx"]], atol=2e-3)   # float16 storage
        assert e["svm_features"].shape == (len(e["idx"]), 23) and e["log_spectrum"].shape[1:] == (32, 32)
    tables = (out / "tables.md").read_text()
    assert "Verdict (test, pre-registered rule)" in tables and "D9 reproduction check" in tables


def test_runs_only_once_and_refuses_leftovers(env):
    kw, tmp = env
    tr.main(split="test", **kw)
    with pytest.raises(RuntimeError, match="already happened"):
        tr.main(split="test", **kw)
    # simulate an interrupted run: outputs but no lock -> refuse, unless discard_partial
    (kw["results_dir"] / tr.LOCK).unlink()
    with pytest.raises(RuntimeError, match="without the lock"):
        tr.main(split="test", **kw)
    tr.main(split="test", discard_partial=True, **kw)
    assert (kw["results_dir"] / tr.LOCK).exists()


def test_missing_model_stops_the_run(env):
    kw, tmp = env
    (kw["weights_dir"] / "cnn_seed2.pt").unlink()
    with pytest.raises(FileNotFoundError):
        tr.main(split="test", **kw)
    assert not (kw["results_dir"] / tr.LOCK).exists()


def test_changed_idx_file_stops_the_run(env):
    kw, tmp = env
    p = kw["split_dir"] / "test.idx"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(RuntimeError, match="does not match"):
        tr.main(split="test", **kw)


def test_smoke_mode_writes_no_lock(env):
    kw, tmp = env
    kw = {**kw, "results_dir": tmp / "smoke"}
    tr.main(split="val", smoke_n=4, **kw)
    assert (tmp / "smoke" / "tables.md").exists() and not (tmp / "smoke" / tr.LOCK).exists()
    assert "SMOKE TEST" in (tmp / "smoke" / "tables.md").read_text()


def test_freeze_needs_a_clean_git_tree(tmp_path):
    run = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)
    run("init", "-q"); run("config", "user.email", "t@t"); run("config", "user.name", "t")
    (tmp_path / "a.txt").write_text("x"); run("add", "."); run("commit", "-qm", "c")
    assert len(tr.git_commit(tmp_path)) == 40
    (tmp_path / "a.txt").write_text("y")
    with pytest.raises(RuntimeError, match="uncommitted"):
        tr.git_commit(tmp_path)


def test_gradcam_selection_and_verdict():
    labels = np.array([0] * 10 + [1] * 10)
    p = np.where(labels == 1, 0.9, 0.1); p[[0, 1, 15]] = 1 - p[[0, 1, 15]]
    idx, group = tr.gradcam_selection(labels, p, n=3)
    assert list(idx[:3]) == [0, 1, 15] and list(group[:3]) == ["real_called_fake", "real_called_fake", "fake_called_real"]
    assert (group == "correct_real").sum() == 3 and (group == "correct_fake").sum() == 3
    assert verdict(0.06, {"a": 0.05, "b": 0.05, "c": 0.05}) == "supported"
    assert verdict(0.05, {"a": 0.05, "b": 0.05, "c": 0.05}) == "falsified"       # equal -> falsified
