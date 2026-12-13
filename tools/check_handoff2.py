"""Handoff 2 (Habiba -> Hana): check every item of the guide's Handoff 2 checklist.

Run on a FRESH Colab runtime after the start cell (00_start.ipynb), from the repo root:
    python tools/check_handoff2.py
Habiba runs it before handing over; Hana runs it to accept the handoff.
Prints one PASS/FAIL line per item and exits with 1 if anything fails.

The key check (guide): on a fresh runtime, all three models (baseline, SVM, reference CNN)
load through the robustness runner's own loading code and, run through the runner on the
clean validation images, reproduce results/val_results.csv; the reference CNN also
reproduces its row of results/cnn_val.csv (confusion matrix included). The two other CNN
seeds are checked the same way against their cnn_val.csv rows.
Takes ~2-3 min on a T4 (test suite + 5 detectors x 10,000 images). Works on CPU too, slower.
Uses train/val only; never opens a test image.
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
SHARED = Path("/content/drive/MyDrive/ai-image-detector-shared")
EXPECTED_FINGERPRINT = "python=0.6394267985 numpy=0.3745401188 torch=0.8822692633"   # Hana, Setup
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")
COUNTS = ("tn", "fp", "fn", "tp")
# A CNN re-run on another device (CPU vs GPU) can differ in the last float bits; one or two
# images exactly at P(fake) = 0.5 could flip. Allowed difference on any metric: 0.0005
# (= 5 of 10,000 images). On the same device type the result is identical (detail says so).
CNN_TOL = 0.0005

results = []


def check(area: str, item: str, ok: bool, detail: str = "") -> bool:
    results.append((area, item, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  [{area}] {item}" + (f"  ({detail})" if detail else ""), flush=True)
    return bool(ok)


def files_exist(area, rels, base=REPO):
    missing = [r for r in rels if not (base / r).exists()]
    check(area, f"{len(rels)} files present" + (f" in {base}" if base != REPO else ""),
          not missing, "missing: " + ", ".join(missing) if missing else "")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(rel: str):
    path = REPO / rel
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def compare(m: dict, ref: dict, tol: float = 0.0):
    """(ok, exact, detail) for computed metrics m against a saved CSV row ref."""
    if ref is None:
        return False, False, "saved row missing"
    exact = all(f"{m[k]:.4f}" == ref[k] for k in METRICS)
    if "tn" in ref and ref["tn"]:
        exact = exact and all(int(m[k]) == int(float(ref[k])) for k in COUNTS)
    worst = max(abs(m[k] - float(ref[k])) for k in METRICS)
    ok = exact or worst <= tol
    detail = f"acc {m['accuracy']:.4f} vs {ref['accuracy']}" + ("" if exact else f", max diff {worst:.4f}")
    return ok, exact, detail + (", identical" if exact else "")


def main(shared: Path = SHARED, run_tests: bool = True, run_models: bool = True) -> int:
    weights = shared / "weights"

    print("Environment")
    from src.check_env import main as check_env_main
    check("env", "installed packages match the pins", check_env_main() == 0)
    from src.seeds import fingerprint
    fp = fingerprint()
    check("env", "seed fingerprint matches Hana's", fp == EXPECTED_FINGERPRINT, fp)
    check("env", "shared Drive folder visible", shared.exists(), str(shared))
    # The P2-1 incident: an interrupted unzip left 70,513 of 120,000 files. Count the train
    # files only (names, no image is opened; the test folder is not touched).
    from src.data import DATA_ROOT
    n_train = sum(1 for _ in DATA_ROOT.rglob("train/*/*.jpg")) if DATA_ROOT.exists() else 0
    check("env", "local dataset unzipped completely (100,000 train files)", n_train == 100_000, f"{n_train} files")

    print("Stage 5B - CNN reproduction")
    files_exist("5B", ["docs/paper_settings.md", "src/models/cnn.py", "src/train.py", "tests/test_cnn.py",
                       "results/cnn_val.csv", "results/cnn_history.csv", "results/cnn_models.json",
                       "results/fig_cnn_training.png", "docs/stage5b_viva_notes.md", "notebooks/05b_cnn.ipynb"])
    cnn_src = (REPO / "src" / "models" / "cnn.py").read_text(encoding="utf-8")
    check("5B", "CNNDetector follows the Detector interface (name + predict_proba)",
          "class CNNDetector" in cnn_src and "def predict_proba" in cnn_src and '"cnn_reference"' in cnn_src)
    man_path = REPO / "results" / "cnn_models.json"
    info = json.loads(man_path.read_text()) if man_path.exists() else {"seeds": {}, "reference_seed": None}
    seeds = info["seeds"]
    check("5B", "3 seeds recorded in cnn_models.json", len(seeds) == 3, ", ".join(sorted(seeds)))
    from src.train import median_seed
    accs = {int(s): float(e["val_accuracy"]) for s, e in seeds.items()}
    ref_seed = info.get("reference_seed")
    check("5B", "reference checkpoint named = median validation seed (D10)",
          bool(accs) and ref_seed == median_seed(accs), f"reference seed {ref_seed}")
    sums_path = weights / "SHA256SUMS.txt"
    sums = {}
    if sums_path.exists():
        for ln in sums_path.read_text().splitlines():
            if ln.strip():
                h, name = ln.split(None, 1)
                sums[name.strip()] = h
    check("5B", "weights/SHA256SUMS.txt in Drive", sums_path.exists())
    for s, e in sorted(seeds.items()):
        f = weights / e["file"]
        actual = sha256(f) if f.exists() else None
        check("5B", f"{e['file']} in Drive matches SHA256SUMS.txt and cnn_models.json",
              actual is not None and actual == sums.get(e["file"]) == e["sha256"],
              actual[:12] if actual else "file missing")
    cnn_rows = {r["model"]: r for r in read_csv("results/cnn_val.csv")}
    check("5B", "cnn_val.csv has 3 seed rows + mean + std",
          all(f"cnn_seed{s}" in cnn_rows for s in seeds) and {"cnn_mean", "cnn_std"} <= set(cnn_rows))
    log = (REPO / "IMPLEMENTATION_LOG.md").read_text(encoding="utf-8")
    check("5B", "5B.5 reproduction verdict in the log", "**5B.5:**" in log and "reproduced" in log)

    print("Stage 7 - Grad-CAM")
    files_exist("7", ["src/explain/gradcam.py", "tests/test_gradcam.py", "results/fig_gradcam.png",
                      "results/fig_gradcam_mean.png", "results/gradcam_stats.csv", "results/gradcam_selection.csv",
                      "results/gradcam_findings.md", "docs/stage7_viva_notes.md", "notebooks/07_gradcam.ipynb"])
    sel = read_csv("results/gradcam_selection.csv")
    check("7", "Grad-CAM images are validation images only (no test path)",
          bool(sel) and not any(r["path"].startswith("test/") for r in sel), f"{len(sel)} images")

    print("Stage 6.6 - robustness with all three models")
    files_exist("6.6", ["results/val_robustness.csv", "results/val_robustness_cnn_seeds.csv",
                        "results/fig_jpeg_curve.png", "results/fig_robustness_resize.png",
                        "results/fig_robustness_blur.png", "results/fig_robustness_noise.png",
                        "tests/test_stage6_6.py", "docs/stage6_6_viva_notes.md"])
    from src.attacks import all_attacks
    n_att = len(all_attacks())
    rob = read_csv("results/val_robustness.csv")
    models = sorted({r["model"] for r in rob})
    check("6.6", f"val_robustness.csv: 3 models x {n_att} attacks",
          models == ["baseline_logreg_pixels", "cnn_reference", "svm_rbf_dip_features"] and len(rob) == 3 * n_att,
          f"{len(rob)} rows, models {models}")
    seed_rows = read_csv("results/val_robustness_cnn_seeds.csv")
    check("6.6", f"val_robustness_cnn_seeds.csv: 3 seeds x {n_att} attacks", len(seed_rows) == 3 * n_att,
          f"{len(seed_rows)} rows")
    rob_src = (REPO / "src" / "eval" / "robustness.py").read_text(encoding="utf-8")
    check("6.6", "runner main() loads the reference CNN next to baseline and SVM",
          "list(load_detectors(weights_dir)) + [load_cnn_detector(weights_dir, RESULTS)]" in rob_src)

    print("Stage 10B.1 - report draft")
    files_exist("10B.1", ["report/sec_related_methods.tex", "report/refs.bib", "report/draft_10B1.tex",
                          "tests/test_report_numbers.py", "docs/stage10b1_viva_notes.md"])
    import importlib.util
    spec = importlib.util.spec_from_file_location("report_numbers", REPO / "tools" / "report_numbers.py")
    rn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rn)
    fresh = {k: v for k, v, _ in rn.collect()}
    tex = (REPO / "report" / "numbers.tex").read_text(encoding="utf-8")
    saved = dict(re.findall(r"\\csname rn@(.+?)\\endcsname\{(.*)\}$", tex, flags=re.M))
    check("10B.1", "report/numbers.tex is up to date with results/", fresh == saved,
          f"{len(saved)} numbers" + ("" if fresh == saved else f", {len(set(fresh.items()) ^ set(saved.items()))} differ"))
    check("10B.1", "no test-set result exists yet (Stage 8A not run)",
          not list((REPO / "results").glob("test_*")))

    print("Checks")
    if run_tests:
        out = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=REPO, capture_output=True, text=True)
        last = (out.stdout.strip().splitlines() or ["no output"])[-1]
        check("checks", "pytest tests/ all pass", out.returncode == 0, last)
    if run_models:
        models_through_runner(weights, seeds, ref_seed, cnn_rows)

    failed = [r for r in results if not r[2]]
    print(f"\nHANDOFF 2: {len(results) - len(failed)}/{len(results)} checks passed"
          + (" - READY for Hana" if not failed else " - NOT ready, fix the FAIL lines"))
    return 1 if failed else 0


def models_through_runner(weights: Path, seeds: dict, ref_seed, cnn_rows: dict):
    """Load the detectors exactly as src/eval/robustness.main() does and score them with
    run_robustness on the clean validation images (attack 'clean' only)."""
    import numpy as np
    from src.attacks import all_attacks
    from src.eval.robustness import RESULTS, load_cnn_detector, load_detectors, run_robustness
    from src.models.common import load_images
    from src.split import load_split
    try:
        detectors = list(load_detectors(weights)) + [load_cnn_detector(weights, RESULTS)]
        detectors += [load_cnn_detector(weights, RESULTS, seed=int(s)) for s in sorted(seeds)]
        check("checks", "all three models load through the runner (+ the 3 CNN seeds)", True,
              ", ".join(d.name for d in detectors))
    except Exception as e:                                         # noqa: BLE001 - report any failure
        check("checks", "all three models load through the runner (+ the 3 CNN seeds)", False, repr(e))
        return
    try:
        items = load_split("val")
        images, labels = load_images(items), np.array([l for _, l in items])
    except Exception as e:                                         # noqa: BLE001 - report any failure
        check("checks", "10,000 validation images load", False, repr(e))
        return
    clean = [a for a in all_attacks() if a.family == "clean"]
    rows = {r["model"]: r for r in run_robustness(detectors, images, labels, attacks=clean, log=lambda *_: None)}
    val_results = {r["model"]: r for r in read_csv("results/val_results.csv") if r["split"] == "val"}
    for name in ("baseline_logreg_pixels", "svm_rbf_dip_features"):
        ok, _, detail = compare(rows[name], val_results.get(name))
        check("checks", f"val_results.csv reproduced through the runner: {name}", ok, detail)
    ok, _, detail = compare(rows["cnn_reference"], val_results.get("cnn_reference"), CNN_TOL)
    check("checks", "val_results.csv reproduced through the runner: cnn_reference", ok, detail)
    ok, _, detail = compare(rows["cnn_reference"], cnn_rows.get(f"cnn_seed{ref_seed}"), CNN_TOL)
    check("checks", f"cnn_val.csv reproduced for the reference checkpoint (seed {ref_seed})", ok, detail)
    for s in sorted(seeds):
        if int(s) == ref_seed:
            continue
        ok, _, detail = compare(rows[f"cnn_seed{s}"], cnn_rows.get(f"cnn_seed{s}"), CNN_TOL)
        check("checks", f"cnn_val.csv reproduced for seed {s}", ok, detail)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared", type=Path, default=SHARED)
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-models", action="store_true", help="skip loading and re-scoring the models")
    a = ap.parse_args()
    sys.exit(main(a.shared, not a.skip_tests, not a.skip_models))
