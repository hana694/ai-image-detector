"""Bonus B3 tests: conversion into CIFAKE's format, the fixed-seed sample, label checks, per-generator
metrics, the slice hash, and a full run on small synthetic parquet files shaped like Tiny-GenImage
(image struct {bytes, path}, label, generator) with tiny frozen 'Core' models. CPU, no download (~20 s).
Run: pytest tests/test_b3.py -q
"""
import io
import json

import numpy as np
import pytest
import torch
from PIL import Image

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

import src.bonus.b3_cross_generator as b3
from src.bonus.b3_cross_generator import (GENERATORS, check_labels, load_slice, per_generator_rows, save_slice,
                                          select_sample, to_cifake_format)
from src.models.baseline import make_baseline, pixels_to_vectors
from src.models.classical import images_to_features, make_svm
from src.models.cnn import CNN_MANIFEST, CifakeCNN, save_cnn
from src.models.common import save_model, sha256_of


def encoded(arr, fmt):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def test_conversion_gives_cifake_format():
    rng = np.random.default_rng(0)
    big = rng.integers(0, 256, (120, 200, 3), dtype=np.uint8)
    big[:, :40] = 0                                   # left border is cut away by the centre crop
    out = to_cifake_format(encoded(big, "PNG"))
    assert out.shape == (32, 32, 3) and out.dtype == np.uint8
    flat = np.zeros((300, 300, 3), dtype=np.uint8) + np.array([200, 30, 30], dtype=np.uint8)
    out2 = to_cifake_format(encoded(flat, "JPEG"))
    assert np.abs(out2.astype(int) - [200, 30, 30]).max() <= 6        # a flat colour survives
    # same pixels from PNG or from (high-quality) JPEG source -> nearly the same 32x32 result
    assert np.abs(to_cifake_format(encoded(flat, "PNG")).astype(int) - out2.astype(int)).max() <= 6


def _meta(n_each=12):
    meta = []
    for gid in GENERATORS:
        for r in range(n_each * (2 if gid == 0 else 1)):
            meta.append({"file": r % 2, "row": 100 * gid + r, "label": int(gid != 0), "generator": gid, "orig_path": ""})
    return meta


def test_sample_is_fixed_and_balanced():
    a = select_sample(_meta(), n_per_generator=5, n_real=10)
    b = select_sample(_meta()[::-1], n_per_generator=5, n_real=10)      # input order does not matter
    assert [(m["file"], m["row"]) for m in a] == [(m["file"], m["row"]) for m in b]
    assert sum(m["generator"] == 0 for m in a) == 10
    assert all(sum(m["generator"] == g for m in a) == 5 for g in range(1, 9))
    assert a != select_sample(_meta(), n_per_generator=5, n_real=10, seed=4)
    with pytest.raises(ValueError):
        select_sample(_meta(), n_per_generator=50, n_real=10)


def test_label_generator_mismatch_refused():
    bad = _meta()
    bad[0]["label"] = 1
    with pytest.raises(ValueError):
        check_labels(bad)
    with pytest.raises(ValueError):
        check_labels([{"label": 1, "generator": 9}])


def test_per_generator_rows():
    g = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    y = (g != 0).astype(int)
    p = np.array([.1, .2, .6, .3, .9, .4, .8, .7])
    rows = {r["generator"]: r for r in per_generator_rows("m", p, y, g)}
    assert rows["real"]["accuracy"] == 0.75                 # 3 of 4 real called REAL
    assert rows["adm"]["accuracy"] == 0.5                   # 1 of 2 called FAKE
    assert rows["biggan"]["accuracy"] == 1.0
    assert rows["biggan"]["auc_vs_real"] == pytest.approx(1.0)
    assert rows["adm"]["auc_vs_real"] == pytest.approx(7 / 8)   # pairs (fake, real) ranked right: 4 + 3 of 8
    assert np.isnan(rows["real"]["auc_vs_real"]) and rows["all"]["n"] == 8


def test_slice_hash_detects_changes(tmp_path):
    X = np.random.default_rng(1).integers(0, 256, (6, 32, 32, 3), dtype=np.uint8)
    y, g = np.array([0, 0, 1, 1, 1, 1]), np.array([0, 0, 1, 2, 3, 4])
    h = save_slice(tmp_path / "s.npz", X, y, g)
    assert np.array_equal(load_slice(tmp_path / "s.npz", h)[0], X)
    save_slice(tmp_path / "s.npz", X, y, g[::-1].copy())
    with pytest.raises(ValueError):
        load_slice(tmp_path / "s.npz", h)


def _fake_parquet(path, start, n_each, seed, gens=tuple(GENERATORS)):
    rng = np.random.default_rng(seed)
    rows = {"image": [], "label": [], "generator": []}
    for gid in gens:
        for i in range(n_each * (2 if gid == 0 else 1)):
            arr = rng.integers(0, 256, (int(rng.integers(40, 90)), int(rng.integers(40, 90)), 3), dtype=np.uint8)
            if gid:                                         # "fakes": brighter
                arr = (arr // 2 + 100).astype(np.uint8)
            fmt = "JPEG" if gid == 0 else "PNG"
            rows["image"].append({"bytes": encoded(arr, fmt), "path": f"{GENERATORS[gid]}_{start + i}.{fmt.lower()}"})
            rows["label"].append(int(gid != 0))
            rows["generator"].append(gid)
    pq.write_table(pa.table(rows), path)


def _core_models(cw, cr):
    rng = np.random.default_rng(2)
    X = rng.integers(0, 256, (60, 32, 32, 3), dtype=np.uint8)
    y = np.arange(60) % 2
    X[y == 1] = (X[y == 1] // 2 + 100).astype(np.uint8)
    hb = save_model(make_baseline(1.0).fit(pixels_to_vectors(X), y), cw / "baseline_logreg.joblib")
    hs = save_model(make_svm(100.0, 0.01, probability=True).fit(images_to_features(X), y), cw / "svm_rbf.joblib")
    (cr / "stage5a_models.json").write_text(json.dumps({"baseline": {"sha256": hb}, "svm": {"sha256": hs}}))
    seeds = {}
    for s in (0, 1, 2):
        torch.manual_seed(s)
        save_cnn(CifakeCNN(), cw / f"cnn_seed{s}.pt", seed=s)
        seeds[str(s)] = {"file": f"cnn_seed{s}.pt", "sha256": sha256_of(cw / f"cnn_seed{s}.pt")}
    (cr / CNN_MANIFEST).write_text(json.dumps({"seeds": seeds, "reference_seed": 0}))


def test_full_run_on_synthetic_parquet(tmp_path, monkeypatch):
    files = [tmp_path / f"v{i}.parquet" for i in range(2)]
    for i, f in enumerate(files):
        _fake_parquet(f, 1000 * i, n_each=4, seed=i)
    cw, cr = tmp_path / "core_w", tmp_path / "core_r"
    cw.mkdir(), cr.mkdir()
    _core_models(cw, cr)
    monkeypatch.setattr(b3, "N_PER_GENERATOR", 5)
    monkeypatch.setattr(b3, "N_REAL", 10)
    res, drive = tmp_path / "res" / "bonus_b3", tmp_path / "drive" / "bonus_b3"
    rows, freq = b3.main(results_dir=res, drive_dir=drive, weights_dir=cw, core_results=cr, paths=files)
    for f in ("b3_manifest.json", "b3_slice.csv", "b3_results.csv", "b3_frequency.csv", "b3_summary.md",
              "fig_b3_detection.png", "fig_b3_radial_d.png"):
        assert (res / f).exists(), f
    man = json.loads((res / "b3_manifest.json").read_text())
    assert man["cifake_test_set_used"] is False and man["original_formats"]["real"] == {"JPEG": 10}
    models = {r["model"] for r in rows}
    assert {"baseline_logreg_pixels", "svm_rbf_dip_features", "cnn_seed0", "cnn_mean", "cnn_std"} <= models
    assert len(freq) == 8 * 16
    assert "Bonus B3" in (res / "b3_summary.md").read_text()
    rows2, _ = b3.main(results_dir=res, drive_dir=drive, weights_dir=cw, core_results=cr, paths=files)  # reuses slice
    assert [r["accuracy"] for r in rows2] == [r["accuracy"] for r in rows]
    with pytest.raises(PermissionError):
        b3.main(results_dir=tmp_path / "results", drive_dir=drive, weights_dir=cw, core_results=cr, paths=files)


def test_generator_missing_from_validation_comes_from_train(tmp_path, monkeypatch):
    """Like the real data: no SD 1.4 (id 5) in validation -> taken from the train files (only id 5 rows);
    a generator found nowhere (here VQDM, id 7) is left out and reported, the run still completes."""
    no5 = tuple(g for g in GENERATORS if g not in (5, 7))
    val = [tmp_path / f"v{i}.parquet" for i in range(2)]
    for i, f in enumerate(val):
        _fake_parquet(f, 1000 * i, n_each=4, seed=i, gens=no5)
    train = [tmp_path / f"t{i}.parquet" for i in range(3)]
    for i, f in enumerate(train):
        _fake_parquet(f, 5000 + 1000 * i, n_each=3, seed=10 + i, gens=(0, 1, 5))
    cw, cr = tmp_path / "core_w", tmp_path / "core_r"
    cw.mkdir(), cr.mkdir()
    _core_models(cw, cr)
    monkeypatch.setattr(b3, "N_PER_GENERATOR", 5)
    monkeypatch.setattr(b3, "N_REAL", 10)
    res, drive = tmp_path / "res" / "bonus_b3", tmp_path / "drive" / "bonus_b3"
    rows, freq = b3.main(results_dir=res, drive_dir=drive, weights_dir=cw, core_results=cr, paths=val, train_paths=train)
    man = json.loads((res / "b3_manifest.json").read_text())
    assert man["from_train_part"] == ["sd14"] and man["generators_left_out"] == ["vqdm"]
    assert man["available_per_generator_validation"]["sd14"] == 0
    assert set(man["files_sha256"]) == {"v0.parquet", "v1.parquet", "t0.parquet", "t1.parquet", "t2.parquet"}
    import csv
    with open(res / "b3_slice.csv", newline="") as f:
        sl = list(csv.DictReader(f))
    assert {r["source_file"] for r in sl if r["generator"] == "sd14"} <= {"t0.parquet", "t1.parquet", "t2.parquet"}
    assert all(r["source_file"].startswith("v") for r in sl if r["generator"] != "sd14")   # others validation-only
    assert sum(r["generator"] == "sd14" for r in sl) == 5
    assert {r["generator"] for r in rows if r["model"] == "cnn_mean"} == {"real", "adm", "biggan", "glide",
                                                                          "midjourney", "sd14", "sd15", "wukong", "all"}
    assert len(freq) == 7 * 16
