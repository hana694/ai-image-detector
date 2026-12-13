"""Handoff 1 (Hana -> Habiba): check every item of the guide's Handoff 1 checklist.

Run on a FRESH Colab runtime after the start cell (00_start.ipynb), from the repo root:
    python tools/check_handoff1.py
Hana runs it before handing over; Habiba runs it to accept the handoff.
Prints one PASS/FAIL line per item and exits with 1 if anything fails.
Takes ~2 min: it runs the whole test suite and re-scores the saved models on the
10,000 validation images to reproduce results/val_results.csv.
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


def first_commit_time(rel: str):
    out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", rel],
                         cwd=REPO, capture_output=True, text=True).stdout.split()
    return int(out[-1]) if out else None


def main(shared: Path = SHARED, run_tests: bool = True) -> int:
    print("Environment")
    files_exist("env", ["notebooks/00_start.ipynb", "requirements.txt", "src/check_env.py", "src/seeds.py"])
    from src.check_env import main as check_env_main, read_pins
    pins = read_pins()
    check("env", "every requirement pinned with ==", len(pins) > 0, f"{len(pins)} packages")
    check("env", "installed packages match the pins", check_env_main() == 0)
    from src.seeds import fingerprint
    fp = fingerprint()
    check("env", "seed fingerprint matches Hana's", fp == EXPECTED_FINGERPRINT, fp)
    check("env", "shared Drive folder visible", shared.exists(), str(shared))

    print("Data and splits")
    files_exist("data", ["src/data.py", "results/data_stats.csv", "results/fig_samples.png",
                         "data/splits/train.idx", "data/splits/val.idx", "data/splits/test.idx", "tests/test_split.py"])
    check("data", "cifake.zip in Drive", (shared / "data" / "cifake.zip").exists())
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for n in ("train", "val", "test"):
        m = re.search(rf"data/splits/{n}\.idx \| \d+ \| `([0-9a-f]{{64}})`", readme)
        actual = sha256(REPO / "data" / "splits" / f"{n}.idx")
        check("data", f"{n}.idx SHA-256 matches README", m is not None and m.group(1) == actual, actual[:12])

    print("Features")
    files_exist("features", ["src/preprocess.py", "src/features/fft.py", "src/features/residual.py",
                             "src/features/texture.py", "src/features/build.py", "tests/test_features.py"])
    cache = shared / "cache" / "features"
    from src.features.build import load_cache
    for s, n in (("train", 90_000), ("val", 10_000)):
        try:
            X, y, _ = load_cache(s, cache)
            check("features", f"{s} cache loads and matches {s}.idx", X.shape == (n, 23), str(X.shape))
        except Exception as e:                                    # noqa: BLE001 - report any failure
            check("features", f"{s} cache loads and matches {s}.idx", False, repr(e))
    test_files = sorted(p.name for p in cache.glob("*test*")) if cache.exists() else []
    check("features", "no test features exist", not test_files, ", ".join(test_files))

    print("Frequency analysis")
    files_exist("frequency", ["results/fig_mean_spectrum.png", "results/fig_spectrum_diff.png", "results/fig_radial.png",
                              "results/fig_residual_mean_spectrum.png", "results/fig_residual_spectrum_diff.png",
                              "results/fig_residual_radial.png", "results/frequency_findings.md"])

    print("Models and metrics")
    files_exist("models", ["src/models/baseline.py", "src/models/classical.py", "src/eval/metrics.py",
                           "results/val_results.csv", "results/svm_grid.csv", "results/feature_ablation.csv",
                           "results/stage5a_models.json"])
    weights = shared / "weights"
    sums = weights / "SHA256SUMS.txt"
    if sums.exists():
        for ln in sums.read_text().splitlines():
            if ln.strip() and ln.split()[1].endswith(".joblib"):
                h, name = ln.split(None, 1)
                f = weights / name.strip()
                check("models", f"{name.strip()} in Drive matches SHA256SUMS.txt", f.exists() and sha256(f) == h)
    else:
        check("models", "weights/SHA256SUMS.txt in Drive", False)

    print("Robustness engine")
    files_exist("robustness", ["src/attacks.py", "src/eval/robustness.py", "tests/test_robustness.py",
                               "results/val_robustness.csv", "results/fig_jpeg_curve.png",
                               "results/fig_robustness_resize.png", "results/fig_robustness_blur.png",
                               "results/fig_robustness_noise.png"])
    doc = (REPO / "src" / "eval" / "robustness.py").read_text(encoding="utf-8")
    check("robustness", "Detector interface documented in the runner docstring", "HOW TO ADD A DETECTOR" in doc)

    print("Records")
    files_exist("records", ["HYPOTHESIS.md", "IMPLEMENTATION_LOG.md", "report/sec_experiments.tex"])
    log = (REPO / "IMPLEMENTATION_LOG.md").read_text(encoding="utf-8")
    check("records", "log contains the Stage 1.5 file-format finding", "1.5 File-format finding" in log)
    t_hyp, t_res = first_commit_time("HYPOTHESIS.md"), first_commit_time("results/val_results.csv")
    check("records", "HYPOTHESIS.md committed before the first model result",
          t_hyp is not None and t_res is not None and t_hyp < t_res)

    print("Checks")
    if run_tests:
        out = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=REPO, capture_output=True, text=True)
        last = (out.stdout.strip().splitlines() or ["no output"])[-1]
        check("checks", "pytest tests/ all pass", out.returncode == 0, last)
    import numpy as np
    from src.eval.metrics import compute_metrics
    from src.models.common import load_images
    from src.models.train import load_detectors
    from src.split import load_split
    items = load_split("val")
    images, labels = load_images(items), np.array([l for _, l in items])
    with open(REPO / "results" / "val_results.csv", newline="") as f:
        saved = {r["model"]: r for r in csv.DictReader(f) if r["split"] == "val"}
    for det in load_detectors(weights):
        m = compute_metrics(labels, det.predict_proba(images))
        ref = saved.get(det.name)
        same = ref is not None and all(f"{m[k]:.4f}" == ref[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc"))
        check("checks", f"val_results.csv reproduced from saved {det.name}", same,
              f"acc {m['accuracy']:.4f} vs {ref['accuracy'] if ref else 'missing'}")

    failed = [r for r in results if not r[2]]
    print(f"\nHANDOFF 1: {len(results) - len(failed)}/{len(results)} checks passed"
          + (" - READY for Habiba" if not failed else " - NOT ready, fix the FAIL lines"))
    return 1 if failed else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared", type=Path, default=SHARED)
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    sys.exit(main(a.shared, not a.skip_tests))
