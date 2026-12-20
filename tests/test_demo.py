"""Stage 9 demo: input handling (9.4), B1 recompression, pictures, results tab vs tables.md,
validation-only examples, and the whole pipeline on synthetic images (no Drive, no weights)."""
import io
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.attacks import jpeg
from src.demo import app
from src.models.cnn import CifakeCNN, CNNDetector

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rgb(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


# ---------------- 9.4 input handling ----------------

def test_32px_rgb_is_used_unchanged():
    x = rgb(32, 32)
    out, notes = app.to_model_input(Image.fromarray(x))
    assert np.array_equal(out, x) and notes == []


def test_box_shrink_is_area_average():
    x = rgb(64, 64, 1)
    out, _ = app.to_model_input(Image.fromarray(x))
    mean = x.reshape(32, 2, 32, 2, 3).astype(float).mean(axis=(1, 3))
    assert out.shape == (32, 32, 3) and np.abs(out - mean).max() <= 1


def test_transparent_png_goes_on_white():
    a = np.zeros((40, 40, 4), np.uint8)            # fully transparent black
    out, notes = app.to_model_input(Image.fromarray(a, "RGBA"))
    assert (out == 255).all() and any("white" in n for n in notes)


def test_grayscale_and_16bit_become_rgb():
    g = np.random.default_rng(2).integers(0, 256, (32, 32), dtype=np.uint8)
    out, notes = app.to_model_input(Image.fromarray(g, "L"))
    assert (out[..., 0] == g).all() and (out[..., 0] == out[..., 2]).all() and any("grayscale" in n for n in notes)
    g16 = Image.fromarray(g.astype(np.uint16) * 257)
    assert g16.mode.startswith("I")
    out16, _ = app.to_model_input(g16)
    assert out16.shape == (32, 32, 3) and out16.dtype == np.uint8 and np.abs(out16[..., 0].astype(int) - g).max() <= 1


def test_palette_float_and_non_square_huge():
    p = Image.fromarray(rgb(50, 50, 3)).convert("P")
    assert app.to_model_input(p)[0].shape == (32, 32, 3)
    assert app.to_model_input(np.random.default_rng(4).random((48, 48, 3)))[0].shape == (32, 32, 3)
    big = Image.new("RGB", (4000, 3000), (10, 200, 30))
    out, notes = app.to_model_input(big)
    assert out.shape == (32, 32, 3) and (out == (10, 200, 30)).all() and any("centre-cropped" in n for n in notes)


def test_exif_rotation_and_size_limit(monkeypatch):
    im = Image.new("RGB", (64, 32), (0, 0, 0))
    exif = im.getexif()
    exif[0x0112] = 6                                 # "rotate 90" (portrait phone photo)
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif.tobytes())
    out, notes = app.to_model_input(Image.open(io.BytesIO(buf.getvalue())))
    assert out.shape == (32, 32, 3) and any("EXIF" in n for n in notes)
    monkeypatch.setattr(app, "MAX_PIXELS", 100)
    with pytest.raises(ValueError, match="too large"):
        app.to_model_input(Image.new("RGB", (20, 20)))


def test_b1_recompress_is_the_stage6_attack():
    x = rgb(32, 32, 5)
    for q in (100, 75, 30):
        assert np.array_equal(app.jpeg_recompress(x, q), jpeg(x[None], q)[0])


def test_pictures_have_display_size():
    x = rgb(32, 32, 6)
    s = app.spectrum_image(x)
    o = app.gradcam_overlay(x, np.random.default_rng(0).random((32, 32)))
    assert s.shape == o.shape == (256, 256, 3) and s.dtype == o.dtype == np.uint8


# ---------------- 9.6 results tab must equal results/tables.md ----------------

def md_rows(section: str) -> dict:
    text = (RESULTS / "tables.md").read_text(encoding="utf-8")
    block = text.split(section, 1)[1].split("\n## ", 1)[0]
    rows = {}
    for line in block.splitlines():
        if line.startswith("| ") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows[cells[0].strip("*")] = cells
    return rows


def test_final_results_match_tables_md():
    clean, robust = app.final_results_tables(RESULTS)
    t1 = md_rows("## Table 1")
    for label, md in [("Baseline (pixels)", "Baseline (pixels)"), ("SVM (DIP features)", "SVM (DIP features)"),
                      ("CNN mean ± std (3 seeds)", "CNN mean ± std (3 seeds)")]:
        mine = clean[clean["Model"] == label].iloc[0].tolist()[1:]
        assert mine == t1[md][1:6], label
    assert clean.iloc[3].tolist()[1:] == t1["CNN reference seed"][1:6]
    t2 = md_rows("## Table 2")
    assert len(robust) == 12
    for row in robust.itertuples(index=False):
        assert list(row) == t2[row[0]][:6], row[0]


def test_results_header_and_figures_exist():
    assert "20,000" in app.results_header(RESULTS)
    for f, _ in app.FAILURE_FIGS:
        assert (RESULTS / f).exists(), f
    assert (RESULTS / "fig_jpeg_curve_test.png").exists()
    assert (RESULTS / "bonus_b4" / "fig_b4_jpeg_curve.png").exists()


# ---------------- examples: validation only ----------------

def test_examples_are_validation_images(tmp_path):
    assert app.pick_demo_examples(tmp_path) == []           # dataset not unzipped -> no examples, no error
    for rel in [r for r, _ in app.read_idx("val")]:
        assert rel.startswith("train/")
    chosen = app.pick_demo_examples(Path("/nonexistent"))
    assert chosen == []
    rng_items = app.read_idx("val")
    for rel, _ in rng_items[:1] + rng_items[-1:]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
    # create exactly the files the fixed seed picks
    import random
    rng = random.Random(app.EXAMPLE_SEED)
    picks = [*rng.sample([r for r, y in rng_items if y == 0], 3), *rng.sample([r for r, y in rng_items if y == 1], 3)]
    for rel in picks:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb(32, 32)).save(tmp_path / rel)
    got = app.pick_demo_examples(tmp_path)
    assert len(got) == 6 and all("/test/" not in g for g in got)


# ---------------- the whole pipeline with stand-in models ----------------

class Const:
    def __init__(self, name, p):
        self.name, self.p = name, p

    def predict_proba(self, images):
        return np.full(len(images), self.p)


@pytest.fixture
def models():
    torch.manual_seed(0)
    cnn = CNNDetector(CifakeCNN(), device="cpu")
    b4 = CNNDetector(CifakeCNN(), name="b4_cnn_jpegaug_seed0", device="cpu")
    return app.DemoModels(Const("baseline_logreg_pixels", 0.2), Const("svm_rbf_dip_features", 0.9), cnn, b4)


def test_analyse_end_to_end(models):
    big = Image.fromarray(rgb(300, 200, 7))
    r = app.analyse_upload(models, big, use_jpeg=True, quality=30)
    assert set(r["probs"]) == {"baseline_logreg_pixels", "svm_rbf_dip_features", "cnn_reference"}
    assert np.array_equal(r["input"], app.jpeg_recompress(r["x32"], 30))
    assert len(r["sweep"]["qualities"]) == 8 and len(r["sweep"]["cnn_reference"]) == 8
    assert 0 <= r["b4"] <= 1 and any("quality 30" in n for n in r["notes"])
    t = app.prediction_table(r["probs"])
    assert t["Verdict"].tolist()[:2] == ["Real", "AI-generated"] and t["Confidence"].tolist()[:2] == ["80.0%", "90.0%"]
    fig = app.plot_sweep(r["sweep"], 30)
    assert len(fig.axes[0].lines) >= 3


def test_gradio_ui_builds(models):
    pytest.importorskip("gradio")
    demo = app.build_demo(models, RESULTS, examples=None)
    assert demo is not None
