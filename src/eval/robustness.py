"""Stage 6.2-6.5: the robustness runner and its figures.

For every attack (src/attacks.py) the runner degrades the RAW validation images and asks
every registered detector for P(fake) on the degraded pixels. Each detector computes its
own features inside predict_proba, so a degraded image always gets degraded features;
the runner never sees, and cannot reuse, cached clean features (the guide's main risk).
All scores go through the shared src/eval/metrics.py.

Writes:
  results/val_robustness.csv          one row per (model, attack): metrics + drop vs clean + PSNR (RGB, luma)
  results/fig_jpeg_curve.png          6.4 accuracy vs JPEG quality, one line per model
  results/fig_robustness_resize.png   6.5 the same for resize, blur and noise
  results/fig_robustness_blur.png
  results/fig_robustness_noise.png

HOW TO ADD A DETECTOR (Stage 6.6, Habiba): write a class with
    name: str
    predict_proba(images: uint8 (N, 32, 32, 3)) -> np.ndarray P(fake), shape (N,)
that computes its own input from the pixels (e.g. CNNDetector normalising and running the
network), and add an instance to the `detectors` list in main(). Nothing else changes.

TEST RULE: validation only until Stage 8A. run_robustness refuses split="test" unless
allow_test=True, which only the single Stage 8A run may pass.

Run from the repo root (CPU, ~10-15 min for 10,000 val images x 12 attacks x 2 models):
    python -m src.eval.robustness

Stage 6.6 (Habiba): main() now also scores the reference CNN (cnn_reference, D10) - the one-line
change agreed in the Handoff. Agreed with Hana in P2-1 Q8: the 3 CNN seeds for the hypothesis go to a
separate file via   python -m src.eval.robustness --cnn-seeds   (seed_drops_main, below).
"""
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.attacks import all_attacks, psnr
from src.eval.metrics import compute_metrics, write_rows
from src.models.cnn import CNN_MANIFEST, load_cnn_detector
from src.models.common import load_images
from src.models.train import WEIGHTS_DIR, load_detectors
from src.split import load_split

RESULTS = Path(__file__).resolve().parents[2] / "results"
# fixed colour + marker per model (colour follows the model, never its rank; marker = second cue)
MODEL_STYLE = {
    "svm_rbf_dip_features": ("#257de0", "o", "SVM (DIP features)"),
    "baseline_logreg_pixels": ("#f47230", "s", "Baseline (pixels)"),
    "cnn_reference": ("#00b894", "^", "CNN (reproduced)"),
}
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13})


def check_detector_output(det, p: np.ndarray, n: int) -> np.ndarray:
    """The interface contract: P(fake) as a finite (n,) array inside [0, 1]."""
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (n,) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError(f"{det.name}: predict_proba must return P(fake) of shape ({n},) in [0, 1]")
    return p


def run_robustness(detectors, images: np.ndarray, labels: np.ndarray, attacks=None,
                   split: str = "val", allow_test: bool = False, log=print, on_scores=None):
    """Score every detector on every degraded copy of `images`. Returns result rows.
    on_scores(model_name, attack, p, degraded): optional callback with every per-image P(fake) and
    the degraded pixels it was computed from (Stage 8A keeps them as per-image predictions)."""
    if split == "test" and not allow_test:
        raise PermissionError("Robustness on the test set runs only inside Stage 8A (allow_test=True).")
    attacks = all_attacks() if attacks is None else attacks
    names = [d.name for d in detectors]
    if len(set(names)) != len(names):
        raise ValueError(f"detector names must be unique: {names}")
    labels = np.asarray(labels).astype(int)
    rows, clean_acc = [], {}
    for atk in attacks:
        t0 = time.time()
        degraded = atk.apply(images)                    # fresh pixels for every attack
        assert degraded.shape == images.shape and degraded.dtype == np.uint8
        quality, quality_y = psnr(images, degraded), psnr(images, degraded, luma=True)
        for det in detectors:
            p = check_detector_output(det, det.predict_proba(degraded), len(labels))
            if on_scores is not None:
                on_scores(det.name, atk, p, degraded)
            m = compute_metrics(labels, p)
            if atk.family == "clean":
                clean_acc[det.name] = m["accuracy"]
            base = clean_acc.get(det.name)
            rows.append({"model": det.name, "split": split, "attack": atk.name, "family": atk.family,
                         "level": atk.level, "n": len(labels), "psnr_db": quality, "psnr_luma_db": quality_y, **m,
                         "acc_drop_vs_clean": (base - m["accuracy"]) if base is not None else float("nan")})
        log(f"  {atk.name:12s} PSNR {quality:6.2f} dB (luma {quality_y:6.2f})  " +
            "  ".join(f"{r['model']} acc {r['accuracy']:.4f}" for r in rows[-len(detectors):]) +
            f"  ({time.time() - t0:.0f} s)")
    return rows


def plot_family(rows, family: str, out: Path, xlabel: str) -> None:
    """Accuracy per model: 'clean' first, then the family's levels (mildest -> harshest)."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    models = list(dict.fromkeys(r["model"] for r in rows))
    for model in models:
        mine = [r for r in rows if r["model"] == model and r["family"] in ("clean", family)]
        xs = ["clean\n(orig. Q75)" if r["family"] == "clean" else r["level"] for r in mine]
        ys = [100 * r["accuracy"] for r in mine]
        colour, marker, label = MODEL_STYLE.get(model, ("#6a4ce2", "D", model))
        ax.plot(xs, ys, color=colour, marker=marker, markersize=8, linewidth=2, label=label)
        ax.annotate(f"{ys[-1]:.1f}%", (len(xs) - 1, ys[-1]), textcoords="offset points",
                    xytext=(8, 0), va="center", fontsize=11, color="#191919")
    ax.axhline(50, color="#999999", linestyle="--", linewidth=1)
    ax.text(0.02, 51, "chance (50%)", color="#666666", fontsize=10, transform=ax.get_yaxis_transform())
    ax.set_xlabel(xlabel)
    ax.set_ylabel("validation accuracy (%)")
    lowest = min(100 * r["accuracy"] for r in rows if r["family"] in ("clean", family))
    ax.set_ylim(min(40, 5 * np.floor(lowest / 5) - 5), 100)
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=12)
    title = {"jpeg": "JPEG compression", "resize": "resizing", "blur": "Gaussian blur", "noise": "Gaussian noise"}
    ax.set_title(f"Accuracy under {title.get(family, family)} (validation, n = {rows[0]['n']:,})", pad=36)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def make_figures(rows, results_dir: Path = RESULTS) -> None:
    plot_family(rows, "jpeg", results_dir / "fig_jpeg_curve.png", "JPEG quality (lower = stronger compression)")
    plot_family(rows, "resize", results_dir / "fig_robustness_resize.png", "resize factor (down, then back to 32x32)")
    plot_family(rows, "blur", results_dir / "fig_robustness_blur.png", "Gaussian blur sigma (pixels)")
    plot_family(rows, "noise", results_dir / "fig_robustness_noise.png", "Gaussian noise sigma (grey levels)")


def sanity_checks(rows, val_results: Path = RESULTS / "val_results.csv", tol_q100: float = 0.01):
    """6.3 on the real run: (a) the clean row equals Stage 5A's val accuracy exactly,
    (b) JPEG Q100 is within `tol_q100` of clean accuracy. Returns a list of messages.
    (a) failing = a bug (the runner path differs from Stage 5A) -> AssertionError.
    (b) failing is reported, not raised: it would mean a detector is fragile even to a
    near-lossless re-encode - a finding to investigate before trusting the curves."""
    msgs = []
    by = {(r["model"], r["attack"]): r for r in rows}
    if Path(val_results).exists():
        with open(val_results, newline="") as f:
            stage5 = {r["model"]: float(r["accuracy"]) for r in csv.DictReader(f) if r["split"] == "val"}
        for (model, attack), r in by.items():
            if attack == "clean" and model in stage5:
                same = abs(round(r["accuracy"], 4) - stage5[model]) < 1e-9
                msgs.append(f"clean == Stage 5A val accuracy for {model}: {r['accuracy']:.4f} vs {stage5[model]:.4f} "
                            f"-> {'OK' if same else 'MISMATCH'}")
                assert same, msgs[-1]
    for (model, attack), r in by.items():
        if attack == "jpeg_q100":
            gap = abs(r["accuracy"] - by[(model, "clean")]["accuracy"])
            msgs.append(f"JPEG Q100 vs clean for {model}: |diff| = {gap:.4f} -> "
                        f"{'OK' if gap <= tol_q100 else 'WARNING: larger than ' + str(tol_q100) + ', investigate'}")
    return msgs


def main(weights_dir: Path = WEIGHTS_DIR, root=None):
    RESULTS.mkdir(parents=True, exist_ok=True)
    items = load_split("val") if root is None else load_split("val", root=root)
    images = load_images(items)
    labels = np.array([l for _, l in items])
    detectors = list(load_detectors(weights_dir)) + [load_cnn_detector(weights_dir, RESULTS)]   # Stage 6.6 (Habiba)
    print(f"val: {len(labels)} images; detectors: {[d.name for d in detectors]}")
    rows = run_robustness(detectors, images, labels)
    write_rows(RESULTS / "val_robustness.csv", rows, key=("model", "split", "attack"))
    make_figures(rows)
    for msg in sanity_checks(rows):
        print(msg)
    print("\nAccuracy (%) per attack:")
    models = [d.name for d in detectors]
    print(f"  {'attack':12s} {'PSNR':>7s} {'luma':>7s} " + " ".join(f"{m[:22]:>23s}" for m in models))
    for atk in all_attacks():
        rs = [r for r in rows if r["attack"] == atk.name]
        print(f"  {atk.name:12s} {rs[0]['psnr_db']:7.2f} {rs[0]['psnr_luma_db']:7.2f} " + " ".join(f"{100 * r['accuracy']:23.2f}" for r in rs))
    print("wrote val_robustness.csv and 4 figures to", RESULTS)
    return rows


SEED_FILE = "val_robustness_cnn_seeds.csv"


def hypothesis_preview(svm_drop: float, cnn_drops) -> str:
    """HYPOTHESIS.md: the prediction (the SVM loses accuracy faster under JPEG) is FALSIFIED if the
    SVM's clean->Q50 drop is smaller than or equal to the CNN's drop (CNN = mean over its 3 seeds)."""
    cnn_mean = float(np.mean(cnn_drops))
    verdict = "supported" if svm_drop > cnn_mean else "falsified"
    return (f"clean->JPEG Q50 accuracy drop: SVM {100 * svm_drop:.2f} points vs CNN mean {100 * cnn_mean:.2f} "
            f"+/- {100 * float(np.std(cnn_drops, ddof=1)) if len(cnn_drops) > 1 else 0.0:.2f} points (3 seeds) "
            f"-> prediction {verdict} on VALIDATION (preview only; the official answer is the Stage 8A test run)")


def seed_drops_main(weights_dir: Path = WEIGHTS_DIR, root=None):
    """Stage 6.6, agreed with Hana (P2-1 Q8): the hypothesis needs the CNN's drop as a MEAN over its
    3 seeds, so all 3 seed models (cnn_seed0/1/2) also go through the same runner and attacks.
    Written to a SEPARATE file, results/val_robustness_cnn_seeds.csv, so val_robustness.csv and the 4
    figures keep exactly 3 models (baseline, SVM, cnn_reference). Validation only.
    Run: python -m src.eval.robustness --cnn-seeds   (after the 3-model run, which provides the SVM row)"""
    items = load_split("val") if root is None else load_split("val", root=root)
    images = load_images(items)
    labels = np.array([l for _, l in items])
    info = json.loads((RESULTS / CNN_MANIFEST).read_text())
    seeds = sorted(info["seeds"], key=int)
    detectors = [load_cnn_detector(weights_dir, RESULTS, seed=int(s)) for s in seeds]
    print(f"val: {len(labels)} images; CNN seeds: {[d.name for d in detectors]}")
    rows = run_robustness(detectors, images, labels)
    write_rows(RESULTS / SEED_FILE, rows, key=("model", "split", "attack"))
    # sanity: each seed's clean accuracy = its row in cnn_val.csv (written in Stage 5B)
    with open(RESULTS / "cnn_val.csv", newline="") as f:
        cnn_val = {r["model"]: float(r["accuracy"]) for r in csv.DictReader(f)}
    for r in rows:
        if r["attack"] == "clean":
            same = abs(round(r["accuracy"], 4) - cnn_val[r["model"]]) < 1e-9
            print(f"clean == Stage 5B val accuracy for {r['model']}: {r['accuracy']:.4f} vs {cnn_val[r['model']]:.4f} "
                  f"-> {'OK' if same else 'MISMATCH'}")
            assert same, r["model"]
    drops = [r["acc_drop_vs_clean"] for r in rows if r["attack"] == "jpeg_q50"]
    with open(RESULTS / "val_robustness.csv", newline="") as f:
        svm = [r for r in csv.DictReader(f) if r["model"] == "svm_rbf_dip_features" and r["attack"] == "jpeg_q50"]
    print("\nAccuracy (%) per attack, CNN seeds:")
    for atk in all_attacks():
        rs = [r for r in rows if r["attack"] == atk.name]
        print(f"  {atk.name:12s} " + "  ".join(f"{r['model']} {100 * r['accuracy']:6.2f}" for r in rs))
    print("\n" + hypothesis_preview(float(svm[0]["acc_drop_vs_clean"]), drops))
    print("wrote", RESULTS / SEED_FILE)
    return rows


if __name__ == "__main__":
    import sys
    seed_drops_main() if "--cnn-seeds" in sys.argv[1:] else main()
