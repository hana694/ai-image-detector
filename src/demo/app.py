"""Stage 9: the Gradio demo (9.1-9.6, with B1 = the live JPEG-quality slider).

What a visitor can do:
  1. Upload ANY image (photo, screenshot, PNG with transparency, grayscale, huge file).
     It is converted to what the models were trained on: one 32x32 RGB image (9.4).
  2. See "Real" or "AI-generated" from all three frozen Core models - baseline (pixels),
     SVM (DIP features) and the CNN reference seed - each with its confidence (9.1).
  3. See WHY: the image's log-magnitude Fourier spectrum (what the FFT features read) and
     the CNN's Grad-CAM map (where the CNN looked). Grad-CAM is CNN-only (9.2).
  4. B1: switch on JPEG recompression and move the quality slider from 100 down to 30.
     The 32x32 image is re-encoded live with the SAME function as the Stage 6 attack
     (src.attacks.jpeg) and every confidence updates (9.3). A small chart shows how the
     CNN's and SVM's P(AI) for THIS image change over the whole quality range.
  5. "Final results" tab: the official test numbers, read from results/test_results.csv and
     results/test_robustness.csv (never retyped), the test JPEG curve and three Stage 8B
     failure figures (9.6).
  6. "Bonus B4 — validation-only experiment" tab: the JPEG-augmented CNN of Bonus B4, kept
     OUT of the Core model list and the final table (it was never evaluated on the test set).

Rules kept here:
  - Models are loaded from Drive and refused if their SHA-256 differs from the hash recorded
    in results/ (stage5a_models.json, cnn_models.json, bonus_b4/b4_models.json).
  - The demo never opens a CIFAKE test image. The optional example gallery uses VALIDATION
    images only (data/splits/val.idx, all under train/) - and those were never trained on.
  - Nothing is retrained and nothing is written to results/ or Drive.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.attacks import jpeg, psnr
from src.eval.robustness import MODEL_STYLE
from src.eval.test_report import pct
from src.explain.gradcam import GradCAM
from src.features.fft import log_spectrum
from src.models.cnn import load_cnn, load_cnn_detector, CNNDetector
from src.models.train import load_detectors
from src.preprocess import preprocess
from src.split import read_idx

DEMO_ROOT = Path(__file__).resolve().parents[2]
DEMO_RESULTS = DEMO_ROOT / "results"
DEMO_SHARED = Path("/content/drive/MyDrive/ai-image-detector-shared")
DEMO_WEIGHTS = DEMO_SHARED / "weights"
DEMO_DATA = Path("/content/data/cifake")       # unzipped by 00_start (only needed for the examples)

MODEL_SIZE = 32                    # the models' input size: tell the audience (guide 9 caution)
MAX_PIXELS = 60_000_000            # refuse bigger uploads (a 60 MP image is ~180 MB of RGB)
SHRINK_FIRST = 1024                # huge images are first shrunk to <= 1024 px (fast, same result at 32 px)
VIEW = 8                           # 32 px shown at 8x = 256 px, nearest neighbour (true pixels)
SWEEP_QUALITIES = (100, 90, 80, 70, 60, 50, 40, 30)
DEFAULT_QUALITY = 75               # CIFAKE's own JPEG quality (Stage 1.5)
EXAMPLE_SEED = 9
B4_TAB = "Bonus B4 — validation-only experiment"

CORE_NAMES = {"baseline_logreg_pixels": "Baseline (pixels)",
              "svm_rbf_dip_features": "SVM (DIP features)",
              "cnn_reference": "CNN (reproduced, reference seed)"}
FAILURE_FIGS = [  # Stage 8B figures (test errors of the frozen models), with what each one shows
    ("fig_errors_cnn_fake_called_real.png", "CNN: AI-generated images it called REAL"),
    ("fig_errors_cnn_real_called_fake.png", "CNN: real photos it called AI-generated"),
    ("fig_errors_svm_fake_called_real.png", "SVM: AI-generated images it called REAL"),
]


# ---------------- 9.4: any upload -> one 32x32 RGB uint8 image ----------------

def to_model_input(image, size: int = MODEL_SIZE):
    """PIL image or numpy array -> (uint8 (size, size, 3), list of notes for the user).

    Steps, each reported in the notes when it changed something:
      EXIF rotation applied (phone photos);
      transparency composited on WHITE (PNG/GIF with alpha);
      grayscale / palette / CMYK / 16-bit -> RGB (grayscale becomes R = G = B);
      centre crop to a square (CIFAKE images are square; no stretching);
      shrink to size x size with BOX filtering = area averaging, the same idea as the Stage 6
      resize attack's down-sampling (no aliasing).
    """
    notes = []
    if image is None:
        raise ValueError("no image")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:                       # e.g. float or 16-bit arrays
            arr = arr.astype(np.float64)
            hi = arr.max() if arr.size else 1.0
            arr = np.clip(arr / (hi if hi > 1.0 else 1.0) * 255.0, 0, 255).astype(np.uint8)
        image = Image.fromarray(arr if arr.ndim == 2 or arr.shape[-1] in (3, 4) else arr[..., 0])
    w, h = image.size
    if w * h > MAX_PIXELS:
        raise ValueError(f"image too large ({w}x{h} = {w * h / 1e6:.0f} MP; limit {MAX_PIXELS / 1e6:.0f} MP)")
    if w < 1 or h < 1:
        raise ValueError("empty image")

    try:
        rotated = ImageOps.exif_transpose(image)
    except Exception:                                   # broken EXIF: keep the pixels as they are
        rotated = image
    if rotated is not None and rotated.size != image.size:
        notes.append("rotated using the photo's EXIF orientation")
    image = rotated if rotated is not None else image

    mode = image.mode
    if mode in ("I;16", "I;16B", "I;16L", "I", "F"):    # 16-bit / float grayscale: scale to 0-255
        a = np.asarray(image, dtype=np.float64)
        hi = a.max() if a.size else 1.0
        image = Image.fromarray(np.clip(a / (hi if hi > 0 else 1.0) * 255.0, 0, 255).astype(np.uint8), "L")
        notes.append(f"{mode} image scaled to 8 bits")
        mode = "L"
    if mode == "P":
        image = image.convert("RGBA" if "transparency" in image.info else "RGB")
        mode = image.mode
    if mode in ("RGBA", "LA", "PA") or (mode == "RGBa"):
        rgba = image.convert("RGBA")
        if np.asarray(rgba)[..., 3].min() < 255:
            notes.append("transparent pixels placed on a white background")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(white, rgba).convert("RGB")
    elif mode in ("L", "1"):
        image = image.convert("RGB")
        notes.append("grayscale image: copied into R, G and B (the models were trained on colour, "
                     "so treat this result with extra caution)")
    elif mode != "RGB":
        image = image.convert("RGB")
        notes.append(f"{mode} colours converted to RGB")

    w, h = image.size
    if max(w, h) > SHRINK_FIRST:                        # fast pre-shrink, keeps the aspect ratio
        image = image.copy()
        image.thumbnail((SHRINK_FIRST, SHRINK_FIRST), Image.BOX)
    if w != h:
        s = min(image.size)
        left, top = (image.size[0] - s) // 2, (image.size[1] - s) // 2
        image = image.crop((left, top, left + s, top + s))
        notes.append(f"centre-cropped from {w}x{h} to a square")
    if image.size != (size, size):
        image = image.resize((size, size), Image.BOX)
        notes.append(f"resized from {w}x{h} to {size}x{size} pixels - the models' input size")
    x = np.asarray(image, dtype=np.uint8).copy()
    assert x.shape == (size, size, 3)
    return x, notes


def jpeg_recompress(x32: np.ndarray, quality: int) -> np.ndarray:
    """B1: re-encode the 32x32 image at `quality` with the exact Stage 6 attack function."""
    return jpeg(x32[None], int(quality))[0]


# ---------------- 9.2: pictures for the "why" panel ----------------

def colourise(a: np.ndarray, cmap: str, vmin: float, vmax: float) -> np.ndarray:
    """2-D float array -> uint8 RGB through a matplotlib colour map (no figure needed)."""
    t = np.clip((a - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    return (matplotlib.colormaps[cmap](t)[..., :3] * 255).round().astype(np.uint8)


def enlarge(img: np.ndarray, factor: int = VIEW) -> np.ndarray:
    """Nearest-neighbour enlargement: every model pixel stays a visible square."""
    return np.repeat(np.repeat(img, factor, axis=0), factor, axis=1)


def spectrum_image(x32: np.ndarray) -> np.ndarray:
    """Centred log-magnitude spectrum of the grayscale image (exactly what the FFT features
    average into rings). The DC term (centre, = mean brightness) dwarfs everything else, so
    the colour scale is set from the other 1023 coefficients - as in the Stage 4 figures."""
    spec = log_spectrum(preprocess(x32))
    c = MODEL_SIZE // 2
    others = np.delete(spec.ravel(), c * MODEL_SIZE + c)
    return enlarge(colourise(spec, "magma", float(others.min()), float(others.max())))


def gradcam_overlay(x32: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Grad-CAM map (32x32 in [0, 1]) blended over the image, both shown at 8x."""
    heat = colourise(cam, "jet", 0.0, 1.0).astype(np.float64)
    out = (1 - alpha) * x32.astype(np.float64) + alpha * heat
    return enlarge(np.clip(out, 0, 255).round().astype(np.uint8))


# ---------------- 9.1: the frozen models ----------------

class DemoModels:
    """The three Core detectors (+ Grad-CAM on the CNN) and, separately, the Bonus B4 CNN."""

    def __init__(self, baseline, svm, cnn: CNNDetector, b4=None, b4_note: str = ""):
        self.core = [baseline, svm, cnn]
        self.cnn = cnn
        self.cam = GradCAM(cnn.model)
        self.b4, self.b4_note = b4, b4_note

    @classmethod
    def load(cls, weights_dir: Path = DEMO_WEIGHTS, results_dir: Path = DEMO_RESULTS, with_b4: bool = True):
        """Every file is SHA-256 checked against results/ by the Stage 5A/5B loaders; CPU is fine."""
        baseline, svm = load_detectors(weights_dir, results_dir)
        cnn = load_cnn_detector(weights_dir, results_dir, device="cpu")
        b4, note = None, ""
        if with_b4:
            try:
                b4, note = load_b4_cnn(weights_dir, results_dir), ""
            except (OSError, KeyError, ValueError) as e:     # missing file or wrong hash: Core demo still runs
                note = f"Bonus B4 model not loaded: {e}"
        return cls(baseline, svm, cnn, b4, note)

    def predict(self, x32: np.ndarray) -> dict:
        """{model name: P(AI-generated)} for one 32x32 image, Core models only."""
        return {d.name: float(d.predict_proba(x32[None])[0]) for d in self.core}

    def gradcam(self, x32: np.ndarray) -> np.ndarray:
        """CNN Grad-CAM for the class the CNN predicted, (32, 32) in [0, 1]."""
        cams, _ = self.cam.maps(x32[None], target="predicted")
        return cams[0]


def load_b4_cnn(weights_dir: Path, results_dir: Path, seed: int = 0) -> CNNDetector:
    """Bonus B4 JPEG-augmented CNN (seed 0, like the Core reference), hash from b4_models.json."""
    info = json.loads((Path(results_dir) / "bonus_b4" / "b4_models.json").read_text())
    entry = info["cnn"]["seeds"][str(seed)]
    model = load_cnn(Path(weights_dir) / "bonus_b4" / entry["file"], entry["sha256"], "cpu")
    return CNNDetector(model, f"b4_cnn_jpegaug_seed{seed}", "cpu")


def verdict_row(name: str, p: float) -> dict:
    """Threshold 0.5 on P(AI) - the same rule as every reported accuracy."""
    fake = p >= 0.5
    return {"Model": name, "Verdict": "AI-generated" if fake else "Real",
            "Confidence": f"{100 * (p if fake else 1 - p):.1f}%", "P(AI-generated)": f"{100 * p:.1f}%"}


def prediction_table(probs: dict) -> pd.DataFrame:
    return pd.DataFrame([verdict_row(CORE_NAMES.get(m, m), p) for m, p in probs.items()])


def quality_sweep(models: DemoModels, x32: np.ndarray, qualities=SWEEP_QUALITIES) -> dict:
    """P(AI) of the SVM and the CNN for this image re-encoded at each quality (one batch each)."""
    batch = np.stack([jpeg_recompress(x32, q) for q in qualities])
    svm, cnn = models.core[1], models.core[2]
    return {"qualities": list(qualities),
            svm.name: svm.predict_proba(batch).tolist(),
            cnn.name: cnn.predict_proba(batch).tolist()}


def plot_sweep(sweep: dict, current_q=None):
    """Line chart: P(AI) vs JPEG quality for this one image. One axis, 0.5 threshold marked,
    same colour + marker per model as every robustness figure."""
    fig, ax = plt.subplots(figsize=(8.0, 3.4), dpi=110)
    qs = sweep["qualities"]
    for m in ("svm_rbf_dip_features", "cnn_reference"):
        colour, marker, label = MODEL_STYLE[m]
        ax.plot(qs, [100 * p for p in sweep[m]], color=colour, marker=marker, markersize=7, linewidth=2, label=label)
    ax.axhline(50, color="#999999", linestyle="--", linewidth=1, label="decision threshold (50%)")
    if current_q is not None:
        ax.axvline(current_q, color="#bbbbbb", linewidth=1, label=f"slider setting (Q{int(current_q)})")
    ax.set_xlim(max(qs) + 3, min(qs) - 3)                      # left = mild, right = strong compression
    ax.set_ylim(-3, 103)
    ax.set_xlabel("JPEG quality of the 32x32 image (lower = stronger compression)")
    ax.set_ylabel("P(AI-generated), %")
    ax.grid(axis="y", color="#e5e5e5")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    return fig


def analyse_upload(models: DemoModels, image, use_jpeg: bool = False, quality: int = DEFAULT_QUALITY,
            with_sweep: bool = True) -> dict:
    """The whole pipeline for one upload; returns plain values (the UI only displays them)."""
    x32, notes = to_model_input(image)
    shown = x32
    if use_jpeg:
        shown = jpeg_recompress(x32, quality)
        p = psnr(x32[None], shown[None], luma=True)
        notes.append(f"JPEG recompression at quality {int(quality)} applied to the 32x32 image "
                     f"(brightness PSNR {'inf' if np.isinf(p) else f'{p:.1f}'} dB vs before)")
    probs = models.predict(shown)
    out = {"x32": x32, "input": shown, "notes": notes, "probs": probs,
           "spectrum": spectrum_image(shown), "gradcam": gradcam_overlay(shown, models.gradcam(shown)),
           "sweep": quality_sweep(models, x32) if with_sweep else None}
    if models.b4 is not None:
        out["b4"] = float(models.b4.predict_proba(shown[None])[0])
    return out


# ---------------- 9.6: final results, read from the stored 8A files ----------------

def final_results_tables(results_dir: Path = DEMO_RESULTS):
    """(clean table, robustness table) as DataFrames of strings, formatted exactly like
    results/tables.md Tables 1-2 (same CSVs, same rounding) - the tests check they match."""
    res = pd.read_csv(Path(results_dir) / "test_results.csv", dtype=str).set_index("model")
    rob = pd.read_csv(Path(results_dir) / "test_robustness.csv", dtype=str)
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    rows = []
    for m, label in [("baseline_logreg_pixels", "Baseline (pixels)"), ("svm_rbf_dip_features", "SVM (DIP features)"),
                     ("cnn_mean", "CNN mean ± std (3 seeds)"), ("cnn_reference", "CNN reference seed (used in this demo)")]:
        if m == "cnn_mean":
            cells = [f"{pct(res.loc[m, c])} ± {pct(res.loc['cnn_std', c])}" for c in cols]
        else:
            cells = [pct(res.loc[m, c]) for c in cols]
        rows.append([label, *cells])
    clean = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])

    acc = {(r.model, r.attack): r for r in rob.itertuples(index=False)}
    attacks = list(dict.fromkeys(rob["attack"]))
    rows = []
    for a in attacks:
        b, s, c, sd, ref = (acc[(m, a)] for m in ("baseline_logreg_pixels", "svm_rbf_dip_features",
                                                  "cnn_mean", "cnn_std", "cnn_reference"))
        rows.append([a, "—" if a == "clean" else "%.2f" % float(b.psnr_luma_db), pct(b.accuracy), pct(s.accuracy),
                     f"{pct(c.accuracy)} ± {pct(sd.accuracy)}", pct(ref.accuracy)])
    robust = pd.DataFrame(rows, columns=["Attack", "PSNR luma (dB)", "Baseline", "SVM", "CNN mean ± std", "CNN reference"])
    return clean, robust


def results_header(results_dir: Path = DEMO_RESULTS) -> str:
    info = json.loads((Path(results_dir) / "test_run.json").read_text())
    n = info.get("n_images", 20000)
    return (f"Official test run (Stage 8A, run once and locked): n = {int(n):,} CIFAKE test images, "
            f"accuracy in %. Numbers are read from `results/test_results.csv` and "
            f"`results/test_robustness.csv` - the same files as `results/tables.md`.")


# ---------------- examples (validation images only, optional) ----------------

def pick_demo_examples(data_root: Path = DEMO_DATA, n_per_class: int = 3, seed: int = EXAMPLE_SEED) -> list:
    """A few VALIDATION images (never trained on, never test) for the example gallery.
    Returns [] when the dataset is not unzipped - the demo works without it."""
    try:
        items = read_idx("val")
    except OSError:
        return []
    rng = random.Random(seed)
    chosen = []
    for label in (0, 1):
        pool = [rel for rel, y in items if y == label]
        chosen += rng.sample(pool, n_per_class)
    paths = []
    for rel in chosen:
        if not rel.startswith("train/"):                 # validation lives inside train/; test/ is never opened
            raise ValueError(f"refusing non-validation example {rel}")
        p = Path(data_root) / rel
        if p.exists():
            paths.append(str(p))
    return paths


# ---------------- the user interface ----------------

INTRO = """# Real or AI-generated? — CIFAKE detector demo
Upload any image. It is **reduced to 32 × 32 pixels**, because that is the size of every CIFAKE image
the models were trained on: the models never see more detail than the small square shown below.
Three frozen models answer: a **baseline** on raw pixels, an **SVM** on our DIP features
(Fourier spectrum rings, noise residual, GLCM texture) and the **CNN** reproduced from Bird & Lotfi (2024).
"""
CAVEAT = ("The models only know CIFAKE: real CIFAR-10 photos vs Stable Diffusion 1.4 images, 32 × 32. "
          "On other cameras or other generators they can be confidently wrong (see Bonus B3 in the report).")


def build_demo(models: DemoModels, results_dir: Path = DEMO_RESULTS, examples=None):
    import gradio as gr

    def run(image, use_jpeg, quality):
        if image is None:
            return None, None, None, None, None, "Upload an image to start.", ""
        try:
            r = analyse_upload(models, image, bool(use_jpeg), int(quality))
        except ValueError as e:
            return None, None, None, None, None, f"**Could not use this image:** {e}", ""
        fig = plot_sweep(r["sweep"], int(quality) if use_jpeg else None)
        notes = "\n".join(f"- {n}" for n in r["notes"]) or "- already 32x32 RGB: used as it is"
        b4 = ("" if "b4" not in r else
              f"**B4 JPEG-augmented CNN (seed 0):** {verdict_row('B4', r['b4'])['Verdict']}, "
              f"P(AI-generated) = {100 * r['b4']:.1f}% (Core CNN on the same pixels: "
              f"{100 * r['probs']['cnn_reference']:.1f}%)")
        return (enlarge(r["input"]), prediction_table(r["probs"]), r["spectrum"], r["gradcam"], fig,
                "**What was done to the upload:**\n" + notes, b4)

    clean, robust = final_results_tables(results_dir)
    with gr.Blocks(title="CIFAKE real vs AI detector", analytics_enabled=False) as demo:
        gr.Markdown(INTRO)
        with gr.Tabs():
            with gr.Tab("Try an image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        inp = gr.Image(type="pil", image_mode=None, label="Your image (any size)", height=300)
                        use_jpeg = gr.Checkbox(value=False, label="B1: recompress as JPEG")
                        quality = gr.Slider(30, 100, value=DEFAULT_QUALITY, step=5,
                                            label="JPEG quality (100 = mild ... 30 = strong compression)")
                        btn = gr.Button("Analyse", variant="primary")
                        if examples:
                            gr.Examples(examples, inputs=inp, label="Validation images: first 3 = REAL, last 3 = AI-generated")
                    with gr.Column(scale=1):
                        seen = gr.Image(label="What the models see: 32 x 32 (shown 8x larger)", height=270,
                                        interactive=False, format="png")
                        table = gr.Dataframe(label="Core models (threshold 50%)", interactive=False)
                        notes = gr.Markdown()
                with gr.Row():
                    spec = gr.Image(label="Fourier spectrum (log magnitude; centre = low frequencies)",
                                    height=270, interactive=False, format="png")
                    cam = gr.Image(label="CNN Grad-CAM (red = most important for its answer)",
                                   height=270, interactive=False, format="png")
                sweep = gr.Plot(label="This image under JPEG compression (B1)")
                gr.Markdown(CAVEAT)
            with gr.Tab("Final results (test set)"):
                gr.Markdown(results_header(results_dir))
                gr.Dataframe(clean, label="Clean test images", interactive=False)
                gr.Dataframe(robust, label="Accuracy under each degradation", interactive=False)
                gr.Image(str(Path(results_dir) / "fig_jpeg_curve_test.png"), label="Accuracy vs JPEG quality (test)",
                         interactive=False)
                gr.Markdown("### Where the models fail (Stage 8B, test errors)")
                with gr.Row():
                    for f, caption in FAILURE_FIGS:
                        gr.Image(str(Path(results_dir) / f), label=caption, interactive=False)
            with gr.Tab(B4_TAB):
                gr.Markdown(f"## {B4_TAB}\nNot part of the Core results and never evaluated on the test set. "
                            "Same CNN as the Core model, trained with a random JPEG quality (50-100) per image "
                            "and epoch. Its numbers are validation numbers only.")
                gr.Image(str(Path(results_dir) / "bonus_b4" / "fig_b4_jpeg_curve.png"),
                         label="Validation accuracy vs JPEG quality (Core vs B4)", interactive=False)
                b4_live = gr.Markdown(models.b4_note or "Analyse an image on the first tab to see the B4 CNN's answer here.")

        outs = [seen, table, spec, cam, sweep, notes, b4_live]
        btn.click(run, [inp, use_jpeg, quality], outs)
        inp.change(run, [inp, use_jpeg, quality], outs)
        use_jpeg.change(run, [inp, use_jpeg, quality], outs)
        quality.release(run, [inp, use_jpeg, quality], outs)
    return demo


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage 9 Gradio demo")
    ap.add_argument("--weights", type=Path, default=DEMO_WEIGHTS)
    ap.add_argument("--no-share", action="store_true", help="local only (no public gradio.live link)")
    ap.add_argument("--no-b4", action="store_true", help="do not load the Bonus B4 model")
    args = ap.parse_args(argv)
    models = DemoModels.load(args.weights, DEMO_RESULTS, with_b4=not args.no_b4)
    print("models loaded and SHA-256 checked:", ", ".join(d.name for d in models.core),
          "| B4:", "yes" if models.b4 is not None else models.b4_note or "skipped")
    demo = build_demo(models, DEMO_RESULTS, pick_demo_examples())
    demo.launch(share=not args.no_share, debug=True, allowed_paths=[str(DEMO_DATA)])


if __name__ == "__main__":
    main()
