"""Stage 8A: code freeze and THE single official test run.

This is the only code in the project that opens the 20,000 CIFAKE test images. Everything after
Stage 8A (8B errors, 9 demo, 10A reproduction, report, slides) READS the files written here and
never evaluates a model on the test images again.

One call of main() does, in this order:
  1. Freeze check: the git working tree must be clean (no uncommitted change), and its commit
     becomes "the frozen code" (written to test_run.json and TEST_RUN.lock). The validation
     numbers must already be recorded in results/val_results.csv (8A.1).
  2. Refuse to run twice: if results/TEST_RUN.lock exists the run stops. If test outputs exist
     WITHOUT the lock (an interrupted run), it also stops; they are deleted unopened only when
     you pass discard_partial=True, and then the same frozen script runs again.
  3. Load ALL models from the shared Drive folder, each SHA-256 checked against its manifest:
     baseline, SVM, CNN seeds 0/1/2 (the reference = median validation seed, D10). Asserts all
     five loaded - a missing model stops the run instead of being skipped silently.
  4. Test images: data/splits/test.idx must match the hash in README.md; 20,000 images opened
     with allow_test=True. Test features are computed in memory by each detector, never cached.
  5. The 12 Stage 6 conditions (clean + 11 attacks) through the SAME runner as validation (run_robustness) ->
     test_robustness.csv; clean rows -> test_results.csv. The CNN appears as its 3 seeds,
     cnn_reference (= the reference seed's predictions, not a second run) and cnn_mean/cnn_std.
  6. Every per-image P(fake) -> test_predictions.csv.gz (model, attack, idx, label, p_fake);
     idx = line number in data/splits/test.idx (0-based).
  7. Grad-CAM of the reference CNN (src/explain/gradcam.py, receptive-field-aligned) for ALL its
     misclassified clean test images + 16 correct REAL + 16 correct FAKE (seed 42) -> gradcam_test.npz.
  8. For clean test images misclassified by ANY of baseline / SVM / reference CNN: the pixels, the
     log spectrum, the SVM's 23 features and the baseline's per-pixel contribution map
     -> test_explain.npz.
  9. Figures + tables.md from the CSVs (src/eval/test_report.py), test_run.json (what ran, where).
 10. SHA-256 of every output -> TEST_SHA256SUMS.txt; then, LAST, the lock file.

Crash safety: every output is first written to a local staging folder; only a complete run is
moved into results/ (small files, pushed to git) and the Drive folder results_8a/ (the two .npz
bundles, too large for git - decision H1). An interrupted run therefore leaves nothing in
results/; the staging folder is wiped unopened at the next start.

Smoke test (8A "Avoid": never run the test script "just to check"): split="val" runs exactly the
same steps on the validation set into /content/smoke_8a/, with no lock and no git check, and
checks that the clean rows reproduce val_results.csv and cnn_val.csv.

Run from the repo root:
    python -m src.eval.test_run --smoke     # validation, any runtime
    python -m src.eval.test_run             # THE test run (T4 GPU, clean git tree)
"""
import csv
import gzip
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.attacks import all_attacks
from src.eval.metrics import METRIC_COLUMNS, write_rows
from src.eval.robustness import run_robustness
from src.eval.test_report import build_report
from src.explain.gradcam import GradCAM
from src.features.build import FEATURE_NAMES
from src.features.fft import log_spectrum
from src.models.baseline import pixels_to_vectors
from src.models.classical import images_to_features
from src.models.cnn import CNN_MANIFEST, load_cnn_detector
from src.models.common import load_images, sha256_of
from src.models.train import MANIFEST, SHARED_DIR, WEIGHTS_DIR, load_detectors
from src.preprocess import preprocess
from src.split import REPO, SPLIT_DIR, load_split, sha256_file

RESULTS = REPO / "results"
DRIVE_OUT = SHARED_DIR / "results_8a"
STAGING = Path("/content/test_run_staging")
SMOKE_DIR = Path("/content/smoke_8a")

LOCK = "TEST_RUN.lock"
SUMS = "TEST_SHA256SUMS.txt"
RUN_INFO = "test_run.json"
RESULT_FILES = ["test_results.csv", "test_robustness.csv", "test_predictions.csv.gz", "tables.md",
                "fig_jpeg_curve_test.png", "fig_robustness_resize_test.png", "fig_robustness_blur_test.png",
                "fig_robustness_noise_test.png", RUN_INFO]
DRIVE_FILES = ["gradcam_test.npz", "test_explain.npz"]

MAIN_MODELS = ("baseline_logreg_pixels", "svm_rbf_dip_features", "cnn_reference")
N_CORRECT_GRADCAM = 16
GRADCAM_SEED = 42
N_TEST = 20_000
N_VAL = 10_000


# ---------------------------------------------------------------- 1-2: freeze and run-once guards

def git_commit(repo: Path = REPO, require_clean: bool = True) -> str:
    """The frozen commit. Refuses a working tree with uncommitted changes: the test numbers must
    belong to code that is in git, so anyone can check out exactly what produced them."""
    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout
    commit = git("rev-parse", "HEAD").strip()
    dirty = git("status", "--porcelain").strip()
    if require_clean and dirty:
        raise RuntimeError("Code freeze: the git working tree has uncommitted changes. Commit and push them first:\n"
                           + dirty)
    return commit


def readme_split_hash(name: str, readme: Path = REPO / "README.md") -> str:
    """The SHA-256 of data/splits/<name>.idx recorded in README.md at Stage 2."""
    m = re.search(rf"data/splits/{name}\.idx \| \d+ \| `([0-9a-f]{{64}})`", Path(readme).read_text())
    if not m:
        raise ValueError(f"README.md has no recorded hash for {name}.idx")
    return m.group(1)


def check_val_recorded(results_dir: Path) -> dict:
    """8A.1: every validation number exists before the freeze (val_results.csv has all 3 models)."""
    with open(Path(results_dir) / "val_results.csv", newline="") as f:
        val = {r["model"]: float(r["accuracy"]) for r in csv.DictReader(f) if r["split"] == "val"}
    missing = [m for m in MAIN_MODELS if m not in val]
    if missing:
        raise RuntimeError(f"8A.1: val_results.csv has no validation row for {missing}")
    return val


def check_not_run(results_dir: Path, drive_dir: Path, discard_partial: bool, log=print) -> None:
    """Run once. Lock present -> stop for good. Outputs without the lock -> an interrupted run:
    stop, or delete them UNOPENED when discard_partial=True (guide: nothing from an incomplete
    run is ever inspected)."""
    if (Path(results_dir) / LOCK).exists():
        raise RuntimeError(f"{LOCK} exists: the official test run has already happened. "
                           "Read its saved files; never evaluate the test set again.")
    leftovers = [Path(results_dir) / f for f in RESULT_FILES + [SUMS]] + [Path(drive_dir) / f for f in DRIVE_FILES + [SUMS]]
    leftovers = [p for p in leftovers if p.exists()]
    if leftovers and not discard_partial:
        raise RuntimeError("Test outputs exist without the lock file (an interrupted run?). Do NOT open them. "
                           "Re-run with discard_partial=True to delete them unopened:\n  "
                           + "\n  ".join(map(str, leftovers)))
    for p in leftovers:
        p.unlink()
        log(f"  deleted unopened: {p}")


# ---------------------------------------------------------------- 3: models

def load_all_models(weights_dir: Path, results_dir: Path, device=None):
    """baseline + SVM (SHA-256 vs stage5a_models.json) and the 3 CNN seeds (vs cnn_models.json).
    Returns (detectors in run order, reference seed). Asserts that all five exist."""
    base, svm = load_detectors(weights_dir, results_dir)
    info = json.loads((Path(results_dir) / CNN_MANIFEST).read_text())
    seeds = sorted(int(s) for s in info["seeds"])
    cnns = [load_cnn_detector(weights_dir, results_dir, seed=s, device=device) for s in seeds]
    dets = [base, svm, *cnns]
    names = [d.name for d in dets]
    expected = ["baseline_logreg_pixels", "svm_rbf_dip_features"] + [f"cnn_seed{s}" for s in seeds]
    assert names == expected and len(seeds) == 3, f"expected {expected} (3 seeds), loaded {names}"
    ref = int(info["reference_seed"])
    assert ref in seeds, f"reference seed {ref} not among {seeds}"
    return dets, ref


# ---------------------------------------------------------------- 5: result rows

AGG_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc", "acc_drop_vs_clean"]


def add_cnn_rows(rows, ref_seed: int):
    """Adds per attack: cnn_reference (a copy of the reference seed's row - same predictions, no
    second run) and cnn_mean / cnn_std over the 3 seeds (std with n-1, as in cnn_val.csv).
    Count columns (tn, fp, fn, tp) are left empty for mean/std."""
    out = list(rows)
    for atk in dict.fromkeys(r["attack"] for r in rows):
        seed_rows = [r for r in rows if r["attack"] == atk and r["model"].startswith("cnn_seed")]
        assert len(seed_rows) == 3, (atk, [r["model"] for r in seed_rows])
        ref = next(r for r in seed_rows if r["model"] == f"cnn_seed{ref_seed}")
        out.append({**ref, "model": "cnn_reference"})
        for stat, fn in (("cnn_mean", np.mean), ("cnn_std", lambda v: np.std(v, ddof=1))):
            agg = {k: ("" if k in ("tn", "fp", "fn", "tp") else v) for k, v in ref.items()}
            agg["model"] = stat
            for col in AGG_COLUMNS:
                agg[col] = float(fn([float(r[col]) for r in seed_rows]))
            out.append(agg)
    return out


def clean_table(rows):
    """test_results.csv: the clean rows, same columns as val_results.csv."""
    cols = ["model", "split", "n"] + METRIC_COLUMNS
    return [{k: r[k] for k in cols} for r in rows if r["attack"] == "clean"]


# ---------------------------------------------------------------- 6: per-image predictions

def write_predictions(path: Path, probs: dict, labels: np.ndarray) -> None:
    """Long format, one line per (model, attack, image): model,attack,idx,label,p_fake (6 decimals).
    The CNN appears as cnn_seed0/1/2 only; cnn_reference = the reference seed (see test_run.json)."""
    idx = np.arange(len(labels))
    with gzip.open(path, "wt", newline="") as f:
        f.write("model,attack,idx,label,p_fake\n")
        for (model, attack), p in probs.items():
            prefix = f"{model},{attack},"
            f.writelines(f"{prefix}{i},{l},{q:.6f}\n" for i, l, q in zip(idx, labels, p))


def read_predictions(path: Path) -> dict:
    """{(model, attack): (idx, label, p_fake)} from test_predictions.csv.gz (used by tests and 8B)."""
    out = {}
    with gzip.open(path, "rt", newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault((r["model"], r["attack"]), []).append((int(r["idx"]), int(r["label"]), float(r["p_fake"])))
    return {k: tuple(np.array(c) for c in zip(*v)) for k, v in out.items()}


# ---------------------------------------------------------------- 7: Grad-CAM bundle

def gradcam_selection(labels: np.ndarray, p_ref: np.ndarray, n: int = None, seed: int = GRADCAM_SEED):
    """ALL misclassified images of the reference CNN + n correct REAL + n correct FAKE (fixed seed;
    fewer only if fewer exist)."""
    n = N_CORRECT_GRADCAM if n is None else n
    pred = (p_ref >= 0.5).astype(int)
    rng = np.random.default_rng(seed)
    wrong = np.flatnonzero(pred != labels)
    pick = lambda pool: np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))
    ok_r = pick(np.flatnonzero((pred == labels) & (labels == 0)))
    ok_f = pick(np.flatnonzero((pred == labels) & (labels == 1)))
    idx = np.concatenate([wrong, ok_r, ok_f]).astype(int)
    group = np.array(["real_called_fake" if labels[i] == 0 else "fake_called_real" for i in wrong]
                     + ["correct_real"] * len(ok_r) + ["correct_fake"] * len(ok_f))
    return idx, group


def gradcam_bundle(cnn_det, images: np.ndarray, labels: np.ndarray, p_ref: np.ndarray) -> dict:
    idx, group = gradcam_selection(labels, p_ref)
    cam = GradCAM(cnn_det.model)
    imgs = images[idx]
    cam_pred, logit = cam.maps(imgs, target="predicted")
    cam_true, _ = cam.maps(imgs, target="true", labels=labels[idx])
    cam_pred13, _ = cam.maps(imgs, target="predicted", upsample=False)
    # the Grad-CAM forward pass must give the same P(fake) as the scoring run (same model, same pixels)
    gap = float(np.max(np.abs(1 / (1 + np.exp(-logit.astype(np.float64))) - p_ref[idx])))
    if gap > 1e-4:
        raise RuntimeError(f"Grad-CAM P(fake) differs from the scored P(fake) by {gap:.2e}")
    return {"idx": idx, "label": labels[idx], "p_fake": p_ref[idx].astype(np.float32), "logit": logit.astype(np.float32),
            "group": group, "images": imgs, "cam_predicted": cam_pred.astype(np.float16),
            "cam_true": cam_true.astype(np.float16), "cam_predicted_13x13": cam_pred13.astype(np.float16),
            "model": np.array(cnn_det.name), "note": np.array(
                "Grad-CAM of the reference CNN on clean test images; maps in [0,1] per image; "
                "cam_predicted = map of the predicted class, cam_true = of the true class; "
                "13x13 cells placed at their receptive-field centres (src/explain/geometry.py)")}


# ---------------------------------------------------------------- 8: explanation bundle

def baseline_contributions(base_det, images: np.ndarray):
    """Logistic regression on standardised pixels: logit = b + sum_i w_i (x_i - mu_i) / s_i.
    Each term w_i (x_i - mu_i) / s_i is pixel i's exact contribution ("weights x pixels" after the
    scaler), so the map sums to logit - b. Returns (contrib (N,32,32,3), logit (N,), b)."""
    scaler, lr = base_det.pipeline.named_steps["scaler"], base_det.pipeline.named_steps["logreg"]
    x = pixels_to_vectors(images).astype(np.float64)
    contrib = lr.coef_[0] / scaler.scale_ * (x - scaler.mean_)
    b = float(lr.intercept_[0])
    logit = contrib.sum(axis=1) + b
    return contrib.reshape(len(images), 32, 32, 3), logit, b


def explain_bundle(dets_by_name: dict, images: np.ndarray, labels: np.ndarray, probs_clean: dict) -> dict:
    wrong = {m: ((probs_clean[m] >= 0.5).astype(int) != labels) for m in MAIN_MODELS}
    idx = np.flatnonzero(np.any([wrong[m] for m in MAIN_MODELS], axis=0))
    imgs = images[idx]
    spectra = np.stack([log_spectrum(preprocess(im)) for im in imgs]).astype(np.float32)
    feats = images_to_features(imgs)
    base = dets_by_name["baseline_logreg_pixels"]
    contrib, logit, b = baseline_contributions(base, imgs)
    gap = float(np.max(np.abs(1 / (1 + np.exp(-logit)) - probs_clean["baseline_logreg_pixels"][idx]))) if len(idx) else 0.0
    if gap > 1e-5:
        raise RuntimeError(f"baseline contribution map does not reproduce P(fake) (gap {gap:.2e})")
    scaler, lr = base.pipeline.named_steps["scaler"], base.pipeline.named_steps["logreg"]
    out = {"idx": idx, "label": labels[idx], "images": imgs, "log_spectrum": spectra,
           "svm_features": feats, "feature_names": np.array(FEATURE_NAMES),
           "baseline_contribution": contrib.astype(np.float16), "baseline_logit": logit.astype(np.float32),
           "baseline_intercept": np.array(b),
           "baseline_weight_map": (lr.coef_[0] / scaler.scale_).reshape(32, 32, 3).astype(np.float32),
           "models": np.array(MAIN_MODELS)}
    for m in MAIN_MODELS:
        out[f"wrong_{m}"] = wrong[m][idx]
        out[f"p_fake_{m}"] = probs_clean[m][idx].astype(np.float32)
    return out


# ---------------------------------------------------------------- 10: hashes

def write_sums(files: dict, path: Path) -> None:
    """files: {label as written in the list: Path}. Lines "<sha256>  <label>" (sha256sum format)."""
    Path(path).write_text("".join(f"{sha256_of(p)}  {label}\n" for label, p in sorted(files.items())))


def verify_sums(sums_path: Path, files: dict) -> None:
    want = dict(reversed(ln.split(None, 1)) for ln in Path(sums_path).read_text().splitlines() if ln.strip())
    for label, p in files.items():
        if sha256_of(p) != want[label]:
            raise RuntimeError(f"{label}: hash after copying differs from the hash written before")


# ---------------------------------------------------------------- the run

def main(split: str = "test", weights_dir: Path = WEIGHTS_DIR, results_dir: Path = None, drive_dir: Path = None,
         staging: Path = STAGING, root=None, require_gpu: bool = True, discard_partial: bool = False,
         smoke_n: int = None, val_results_dir: Path = RESULTS, check_git: bool = True,
         split_dir: Path = SPLIT_DIR, readme: Path = REPO / "README.md", log=print):
    """split='test': THE official run (writes results/ + Drive results_8a/, then the lock).
    split='val' : the smoke test of the same code (writes SMOKE_DIR, no lock, no git check).
    smoke_n     : validation only - use the first smoke_n/2 REAL and FAKE images (quick check)."""
    import torch
    t_start = time.time()
    official = split == "test"
    if split not in ("test", "val"):
        raise ValueError("split must be 'test' or 'val'")
    if official and smoke_n is not None:
        raise ValueError("smoke_n is for the validation smoke test only")
    results_dir = Path(results_dir) if results_dir is not None else (RESULTS if official else SMOKE_DIR / "results")
    drive_dir = Path(drive_dir) if drive_dir is not None else (DRIVE_OUT if official else SMOKE_DIR / "drive")
    cuda = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda else "cpu"
    if official and require_gpu and not cuda:
        raise RuntimeError("Stage 8A runs on a GPU runtime (Runtime -> Change runtime type -> T4 GPU).")

    log(f"Stage 8A {'OFFICIAL TEST RUN' if official else 'SMOKE TEST on validation'} - device {device_name}")
    commit = git_commit(require_clean=official and check_git) if check_git else "not checked"
    log(f"  frozen commit: {commit}")
    val_acc = check_val_recorded(val_results_dir)
    if official:
        check_not_run(results_dir, drive_dir, discard_partial, log)
    if Path(staging).exists():
        shutil.rmtree(staging)                       # leftovers of an interrupted run: removed unopened
    (Path(staging) / "results").mkdir(parents=True)
    (Path(staging) / "drive").mkdir(parents=True)
    s_res, s_drv = Path(staging) / "results", Path(staging) / "drive"

    # 3. models
    dets, ref_seed = load_all_models(weights_dir, val_results_dir)
    by_name = {d.name: d for d in dets}
    log(f"  models (SHA-256 checked): {list(by_name)}; reference CNN = seed {ref_seed}")

    # 4. images
    idx_hash = sha256_file(Path(split_dir) / f"{split}.idx")
    if idx_hash != readme_split_hash(split, readme):
        raise RuntimeError(f"data/splits/{split}.idx does not match its hash in README.md")
    items = load_split(split, split_dir=split_dir) if root is None else load_split(split, root=root, split_dir=split_dir)
    if smoke_n is not None:
        lab = np.array([l for _, l in items])
        keep = np.concatenate([np.flatnonzero(lab == c)[: smoke_n // 2] for c in (0, 1)])
        items = [items[i] for i in np.sort(keep)]
    images = load_images(items, allow_test=official)
    labels = np.array([l for _, l in items], dtype=int)
    expected_n = (N_TEST if official else N_VAL) if smoke_n is None else len(items)
    assert len(labels) == expected_n and images.shape == (expected_n, 32, 32, 3), (images.shape, expected_n)
    log(f"  {split}: {len(labels)} images ({int((labels == 0).sum())} REAL, {int((labels == 1).sum())} FAKE), idx sha {idx_hash[:12]}")

    # 5-6. the 12 conditions (clean + 11 attacks), every per-image P(fake) kept
    probs = {}
    def keep(model, atk, p, degraded):
        probs[(model, atk.name)] = np.asarray(p, dtype=np.float32)
    t0 = time.time()
    rows = run_robustness(dets, images, labels, split=split, allow_test=official, log=log, on_scores=keep)
    t_attacks = time.time() - t0
    rows = add_cnn_rows(rows, ref_seed)
    write_rows(s_res / "test_robustness.csv", rows, key=("model", "split", "attack"), replace_all=True)
    write_rows(s_res / "test_results.csv", clean_table(rows), key=("model", "split"), replace_all=True)
    write_predictions(s_res / "test_predictions.csv.gz", probs, labels)
    log(f"  wrote test_robustness.csv ({len(rows)} rows), test_results.csv, test_predictions.csv.gz ({len(probs)} x {len(labels)})")

    # 7-8. explanation files (clean images only)
    probs_clean = {m: probs[(m, "clean")] for m in by_name}
    probs_clean["cnn_reference"] = probs_clean[f"cnn_seed{ref_seed}"]
    by_name["cnn_reference"] = by_name[f"cnn_seed{ref_seed}"]
    gc = gradcam_bundle(by_name["cnn_reference"], images, labels, probs_clean["cnn_reference"])
    np.savez_compressed(s_drv / "gradcam_test.npz", **gc)
    ex = explain_bundle(by_name, images, labels, probs_clean)
    np.savez_compressed(s_drv / "test_explain.npz", **ex)
    log(f"  wrote gradcam_test.npz ({len(gc['idx'])} images) and test_explain.npz ({len(ex['idx'])} images)")

    # smoke check: the same code reproduces the recorded validation numbers
    if not official and smoke_n is None:
        clean = {r["model"]: float(r["accuracy"]) for r in rows if r["attack"] == "clean"}
        with open(Path(val_results_dir) / "cnn_val.csv", newline="") as f:
            cnn_val = {r["model"]: float(r["accuracy"]) for r in csv.DictReader(f)}
        for m, v in list(val_acc.items()) + [(k, v) for k, v in cnn_val.items() if k.startswith("cnn_seed")]:
            same = abs(round(clean[m], 4) - v) < 1e-9
            log(f"  smoke check {m}: clean {clean[m]:.4f} vs recorded {v:.4f} -> {'OK' if same else 'MISMATCH'}")
            assert same, m

    # 9. run record, figures, tables
    s5a = json.loads((Path(val_results_dir) / MANIFEST).read_text())
    cnn = json.loads((Path(val_results_dir) / CNN_MANIFEST).read_text())
    info = {"stage": "8A", "split": split, "official": official, "commit": commit,
            "started_utc": datetime.fromtimestamp(t_start, timezone.utc).isoformat(timespec="seconds"),
            "device": device_name, "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "n_images": int(len(labels)), "n_real": int((labels == 0).sum()),
            "n_fake": int((labels == 1).sum()), "idx_file": f"data/splits/{split}.idx", "idx_sha256": idx_hash,
            "models": {"baseline_logreg_pixels": s5a["baseline"]["sha256"], "svm_rbf_dip_features": s5a["svm"]["sha256"],
                       **{f"cnn_seed{s}": e["sha256"] for s, e in cnn["seeds"].items()}},
            "cnn_reference": f"cnn_seed{ref_seed}", "attacks": [a.name for a in all_attacks()],
            "attack_seconds": round(t_attacks), "gradcam_images": int(len(gc["idx"])),
            "explain_images": int(len(ex["idx"])), "drive_files": [f"results_8a/{f}" for f in DRIVE_FILES]}
    (s_res / RUN_INFO).write_text(json.dumps(info, indent=1))
    build_report(s_res, val_dir=val_results_dir, log=log)

    # 10. hashes, move into place, lock last
    res_files = {f"results/{f}": s_res / f for f in RESULT_FILES}
    drv_files = {f"results_8a/{f}": s_drv / f for f in DRIVE_FILES}
    missing = [k for k, p in {**res_files, **drv_files}.items() if not p.exists()]
    assert not missing, f"outputs missing: {missing}"
    write_sums({**res_files, **drv_files}, s_res / SUMS)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    Path(drive_dir).mkdir(parents=True, exist_ok=True)
    final = {}
    for label, p in res_files.items():
        final[label] = Path(results_dir) / p.name
        shutil.copyfile(p, final[label])
    for label, p in drv_files.items():
        final[label] = Path(drive_dir) / p.name
        shutil.copyfile(p, final[label])
    shutil.copyfile(s_res / SUMS, Path(results_dir) / SUMS)
    shutil.copyfile(s_res / SUMS, Path(drive_dir) / SUMS)
    verify_sums(Path(results_dir) / SUMS, final)
    if official:
        lock = {"commit": commit, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "device": device_name, "sums_sha256": sha256_of(Path(results_dir) / SUMS)}
        (Path(results_dir) / LOCK).write_text(json.dumps(lock, indent=1) + "\n")
    shutil.rmtree(staging)
    log(f"done in {(time.time() - t_start) / 60:.1f} min -> {results_dir} and {drive_dir}"
        + (f"; {LOCK} written" if official else " (smoke test: no lock)"))
    return rows


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--smoke" in args:
        n = next((int(a.split("=", 1)[1]) for a in args if a.startswith("--n=")), None)
        main(split="val", smoke_n=n, check_git=False)
    else:
        main(split="test", discard_partial="--discard-partial" in args)
