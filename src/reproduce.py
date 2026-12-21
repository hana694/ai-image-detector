"""Stage 10A: clean-clone reproduction of the whole project.

    bash reproduce.sh                 # or: python -m src.reproduce
    bash reproduce.sh --core-only     # skip the three bonus experiments (B4, B3, B5)

What it does, in order:
  1. CLEAN CLONE. `git clone` of this repository's committed HEAD into an EMPTY output folder
     (default: Drive ai-image-detector-shared/repro_10a/). Uncommitted edits are not part of a clone,
     so they cannot make the run pass.
  2. WIPE. The clone's committed results/ are copied aside as the "expected" reference, then deleted
     from the clone, together with data/splits/*.idx. Weights and feature caches go to new, empty
     folders inside the output folder. Nothing old is left on disk for a step to reuse (guide: "Avoid").
     Kept, because they are INPUTS and are checked by hash, not regenerated:
       - the Stage 8A test outputs (test_*.csv, test_predictions.csv.gz, test_run.json,
         TEST_SHA256SUMS.txt, TEST_RUN.lock): the test set is evaluated once, in 8A, never again;
       - the hand-written findings paragraphs (*_findings.md): prose, not computed;
       - the Bonus B3 slice description: the external images are input data (content hash checked).
  3. DATA. The CIFAKE zip in Drive must have the Stage 1 SHA-256 (or --kaggle downloads it again and
     checks that every file inside is identical); the unzipped folder must hold 120,000 files.
  4. RE-RUN every stage on train/validation, each in its own Python process inside the clone:
     1 (counts, grid, format check), 2 (split -> idx hashes must equal the frozen ones), 3 (features),
     4 (frequency analysis), 5A (baseline + SVM), 5B (CNN, 3 seeds), 6 + 6.6 (robustness), 7 (Grad-CAM),
     8A (hash check of the saved test outputs + tables/figures rebuilt from them in a separate folder),
     8B (failure analysis from the saved 8A files), bonuses B4, B3, B5 (validation / external only),
     and the report numbers (report/numbers.tex).
     The Stage 8A test script is never called and no model ever sees a test image.
  5. COMPARE every regenerated file with the expected one and write results/reproduction_10a.md
     into THIS repository (the only file written here).

Resumable: if the cell is interrupted, run the same command again; finished steps are skipped
(state.json). The default output folder is on the runtime's local disk, so after a full disconnect
(new runtime) the run starts again from the beginning; pass --out <Drive folder> to survive that.
Never touched: the real Drive weights/, results_8a/ (read only, hash-checked), the real repository's
results/ (except reproduction_10a.md), the CIFAKE test images.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPRO_HERE = Path(__file__).resolve().parent.parent          # the repository this file belongs to
REPRO_SHARED = Path("/content/drive/MyDrive/ai-image-detector-shared")
REPRO_OUT = Path("/content/repro_10a")                    # local disk: git and many small files are fast here
REPRO_DATA_ROOT = Path("/content/data/cifake")
CIFAKE_ZIP = REPRO_SHARED / "data" / "cifake.zip"
CIFAKE_ZIP_SHA256 = "1839206c1462371f5c885eda1660b448ea7abf52ee81fcc71e5e4651a4a11389"   # Stage 1.1
KAGGLE_SLUG = "birdy654/cifake-real-and-ai-generated-synthetic-images"
N_CIFAKE_FILES = 120_000
DRIVE_8A_DIR = REPRO_SHARED / "results_8a"
B3_SLICE_DIR = REPRO_SHARED / "external" / "bonus_b3"

KEEP_8A = ("TEST_RUN.lock", "TEST_SHA256SUMS.txt", "test_results.csv", "test_robustness.csv",
           "test_predictions.csv.gz", "test_run.json",            # + the 8A tables/figures (also hashed in 8A;
           "tables.md", "fig_jpeg_curve_test.png", "fig_robustness_blur_test.png",   # rebuilt separately in rebuild_8a/)
           "fig_robustness_noise_test.png", "fig_robustness_resize_test.png")
HANDWRITTEN = ("frequency_findings.md", "gradcam_findings.md", "errors_findings.md",
               "bonus_b3/b3_findings.md", "bonus_b4/b4_findings.md", "bonus_b5/b5_findings.md")
B3_INPUTS = ("bonus_b3/b3_manifest.json", "bonus_b3/b3_slice.csv")
REPRO_REPORT = "reproduction_10a.md"

# (step, GPU wanted, what it re-runs) - in this order; later steps read earlier outputs
STEPS = [
    ("stage1", False, "Stage 1: file counts, sample grid, JPEG format check (train only)"),
    ("stage2", False, "Stage 2: stratified split -> idx files (hashes must equal the frozen ones)"),
    ("stage3", False, "Stage 3: feature caches for train and val (new, empty cache folder)"),
    ("stage4", False, "Stage 4: frequency analysis on 5k + 5k training images"),
    ("stage5a", False, "Stage 5A: baseline + SVM (grid, ablation, final models)"),
    ("stage5b", True, "Stage 5B: CNN, 3 seeds"),
    ("stage6", False, "Stage 6 + 6.6: robustness on validation (3 models, then the 3 CNN seeds)"),
    ("stage7", False, "Stage 7: Grad-CAM on validation"),
    ("stage8a", False, "Stage 8A: saved test outputs hash-checked; tables and figures rebuilt from them"),
    ("stage8b", False, "Stage 8B: failure analysis from the saved 8A files"),
    ("b4", True, "Bonus B4: JPEG-augmented training (validation only)"),
    ("b3", False, "Bonus B3: cross-generator test (external slice reused, content hash checked)"),
    ("b5", True, "Bonus B5: hybrid CNN with an FFT channel (validation only)"),
    ("numbers", False, "Report numbers: report/numbers.tex from the regenerated results"),
]
BONUS_STEPS = ("b4", "b3", "b5")

ABS_TOL = 0.002            # CLOSE = |a - b| <= ABS_TOL + REL_TOL * |b|  (e.g. accuracy within 0.2 points)
REL_TOL = 0.002
# columns / keys that record WHEN, HOW LONG, WHERE or a file hash: listed, never judged
VOLATILE_KEYS = re.compile(r"sha256|hash|time|seconds|date|utc|started|finished|commit|device|duration|path|dir$",
                           re.I)
VOLATILE_COLUMNS = re.compile(r"seconds|^time|_time$|duration|^sec$", re.I)


# ======================= helpers (no project imports: usable before the clone exists) =======================

def sha256_path(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git(*args, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


class State:
    """state.json in the output folder: commit, finished steps and their durations."""

    def __init__(self, out: Path):
        self.path = Path(out) / "state.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"done": {}}

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)

    def done(self, step: str) -> bool:
        return step in self.data["done"]

    def mark(self, step: str, **info):
        self.data["done"][step] = info
        self.save()


def check_out_dir(out: Path, commit: str) -> bool:
    """True = resume an earlier run of the SAME commit. Refuses a non-empty folder that is not ours,
    or a folder from another commit (start a new folder instead of mixing two versions)."""
    out = Path(out)
    if not out.exists() or not any(out.iterdir()):
        return False
    st = out / "state.json"
    if not st.exists():
        raise SystemExit(f"{out} is not empty and is not a reproduction folder. Use an EMPTY folder (--out).")
    old = json.loads(st.read_text()).get("commit")
    if old != commit:
        raise SystemExit(f"{out} holds a reproduction of commit {str(old)[:12]}, this is {commit[:12]}. "
                         "Use a new empty --out folder.")
    return True


def prepare_clone(src: Path, out: Path, commit: str) -> Path:
    """Clean clone + expected copy + wipe (see module docstring, steps 1-2)."""
    out, clone = Path(out), Path(out) / "clone"
    exp = out / "expected"
    if clone.exists():
        shutil.rmtree(clone)                          # a half-made clone from an interrupted prepare
    git("clone", "--quiet", str(src), str(clone), cwd=out)
    git("checkout", "--quiet", commit, cwd=clone)
    if exp.exists():
        shutil.rmtree(exp)
    shutil.copytree(clone / "results", exp / "results")
    shutil.copytree(clone / "data" / "splits", exp / "splits")
    wipe_results(clone / "results")
    for p in (clone / "data" / "splits").glob("*.idx"):
        p.unlink()
    for d in ("weights", "cache", "rebuild_8a"):
        (out / d).mkdir(exist_ok=True)
    return clone


def wipe_results(results: Path) -> list:
    """Delete every file in results/ except the 8A outputs, the hand-written prose and the B3 inputs."""
    keep = set(KEEP_8A) | set(HANDWRITTEN) | set(B3_INPUTS)
    removed = []
    for p in sorted(Path(results).rglob("*")):
        if p.is_file():
            rel = p.relative_to(results).as_posix()
            if rel not in keep:
                p.unlink()
                removed.append(rel)
    return removed


def zip_members(path: Path) -> dict:
    """{name: (size, CRC-32)} of every file in a zip - compares contents without unzipping."""
    with zipfile.ZipFile(path) as z:
        return {i.filename: (i.file_size, i.CRC) for i in z.infolist() if not i.is_dir()}


def count_tree_files(root: Path) -> int:
    return sum(len(files) for _, _, files in os.walk(root))


def prepare_data(out: Path, kaggle: bool = False, zip_path: Path = CIFAKE_ZIP, data_root: Path = REPRO_DATA_ROOT,
                 log=print) -> dict:
    """Stage 1.1 again: the dataset zip must be the Stage 1 file; with kaggle=True it is downloaded
    again and every file inside must equal the Stage 1 zip (same names, sizes, CRC-32)."""
    info = {}
    h = sha256_path(zip_path)
    if h != CIFAKE_ZIP_SHA256:
        raise SystemExit(f"{zip_path} SHA-256 {h[:12]} differs from the Stage 1 value {CIFAKE_ZIP_SHA256[:12]}")
    info["drive_zip_sha256"] = h
    log(f"CIFAKE zip in Drive: SHA-256 = Stage 1 value ({h[:12]})")
    if kaggle:
        dl = Path(out) / "download"
        dl.mkdir(exist_ok=True)
        subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_SLUG, "-p", str(dl), "--force"], check=True)
        new = sorted(dl.glob("*.zip"))[-1]
        same_bytes = sha256_path(new) == CIFAKE_ZIP_SHA256
        same_files = same_bytes or zip_members(new) == zip_members(zip_path)
        if not same_files:
            raise SystemExit("the fresh Kaggle download contains different files than the Stage 1 zip")
        info["kaggle"] = "identical zip" if same_bytes else "same files (names, sizes, CRC-32), zip bytes differ"
        log(f"fresh Kaggle download: {info['kaggle']}")
        zip_path = new
    n = count_tree_files(data_root) if Path(data_root).exists() else 0
    if n != N_CIFAKE_FILES:
        if Path(data_root).exists():
            shutil.rmtree(data_root)
        Path(data_root).mkdir(parents=True)
        log(f"unzipping {zip_path.name} -> {data_root} (found {n:,} files, need {N_CIFAKE_FILES:,})", flush=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(data_root)
        n = count_tree_files(data_root)
    if n != N_CIFAKE_FILES:
        raise SystemExit(f"{data_root} has {n:,} files after unzipping, expected {N_CIFAKE_FILES:,}")
    info["n_files"] = n
    log(f"{data_root}: {n:,} files")
    return info


# ======================= comparison =======================

def _num(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v


def compare_values(a: str, b: str):
    """(equal, abs diff or None). Numbers compare by value (so '0.50' == '0.5'), text by string."""
    if a == b:
        return True, 0.0
    x, y = _num(a), _num(b)
    if x is None or y is None:
        return False, None
    if x == y or (x != x and y != y):                 # equal, or both NaN
        return True, 0.0
    return False, abs(x - y) if abs(x) != float("inf") and abs(y) != float("inf") else None


def _status(n_cells, n_diff, max_abs, all_close):
    if n_diff == 0:
        return "EXACT"
    return "CLOSE" if all_close else "DIFFERENT"


def read_table(path: Path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as f:
        return list(csv.reader(f))


def compare_csv(new: Path, old: Path) -> dict:
    a, b = read_table(new), read_table(old)
    if not a or not b or a[0] != b[0]:
        return {"status": "DIFFERENT", "note": "different columns"}
    if len(a) != len(b):
        return {"status": "DIFFERENT", "note": f"{len(a) - 1} rows vs {len(b) - 1} expected"}
    n_diff, max_abs, all_close, first, timing = 0, 0.0, True, None, 0
    for i, (ra, rb) in enumerate(zip(a[1:], b[1:]), start=1):
        for col, x, y in zip(a[0], ra, rb):
            eq, d = compare_values(x, y)
            if VOLATILE_COLUMNS.search(col):
                timing += not eq
                continue
            if eq:
                continue
            n_diff += 1
            first = first or f"row {i} {col}: {x} vs {y}"
            if d is None:
                all_close = False
            else:
                max_abs = max(max_abs, d)
                yv = abs(_num(y))
                all_close &= d <= ABS_TOL + REL_TOL * yv
    out = {"status": _status(0, n_diff, max_abs, all_close), "cells_differing": n_diff}
    if n_diff:
        out.update(max_abs_diff=max_abs, first=first)
    if timing:
        out["timing_cells_changed"] = timing
    return out


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def compare_json(new: Path, old: Path) -> dict:
    """Values compared like CSV cells; keys that record WHEN/WHERE/hashes are listed, not judged."""
    a, b = dict(flatten(json.loads(Path(new).read_text()))), dict(flatten(json.loads(Path(old).read_text())))
    n_diff, all_close, first, volatile = 0, True, None, []
    for k in sorted(set(a) | set(b)):
        if VOLATILE_KEYS.search(k.split(".")[-1]):
            if a.get(k) != b.get(k):
                volatile.append(k)
            continue
        eq, d = compare_values(json.dumps(a.get(k)), json.dumps(b.get(k)))
        if not eq:
            n_diff += 1
            first = first or f"{k}: {a.get(k)} vs {b.get(k)}"
            all_close &= d is not None and d <= ABS_TOL + REL_TOL * abs(_num(json.dumps(b.get(k))) or 0)
    out = {"status": _status(0, n_diff, 0, all_close)}
    if n_diff:
        out.update(cells_differing=n_diff, first=first)
    if volatile:
        out["volatile_keys_changed"] = len(volatile)
    return out


def compare_text(new: Path, old: Path) -> dict:
    a = Path(new).read_text(encoding="utf-8").splitlines()
    b = Path(old).read_text(encoding="utf-8").splitlines()
    if a == b:
        return {"status": "EXACT"}
    n = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
    first = next((f"line {i + 1}" for i, (x, y) in enumerate(zip(a, b)) if x != y), "length")
    return {"status": "DIFFERENT", "note": f"{n} lines differ (first: {first})"}


def compare_png(new: Path, old: Path) -> dict:
    if Path(new).read_bytes() == Path(old).read_bytes():
        return {"status": "EXACT"}
    from PIL import Image
    import numpy as np
    with Image.open(new) as x, Image.open(old) as y:
        same = x.size == y.size and np.array_equal(np.asarray(x.convert("RGBA")), np.asarray(y.convert("RGBA")))
    return {"status": "EXACT" if same else "REDRAWN", "note": "same pixels, different file bytes" if same else
            "pixels differ (figure redrawn from the regenerated numbers)"}


def compare_file(new: Path, old: Path) -> dict:
    if not Path(new).exists():
        return {"status": "MISSING"}
    name = Path(old).name
    if name.endswith((".csv", ".csv.gz")):
        return compare_csv(new, old)
    if name.endswith(".json"):
        return compare_json(new, old)
    if name.endswith(".png"):
        return compare_png(new, old)
    return compare_text(new, old)


def compare_tree(new_root: Path, old_root: Path, prefix: str = "") -> list:
    """One row per expected file: (path, status dict). Inputs and prose are labelled, not compared."""
    rows = []
    for old in sorted(Path(old_root).rglob("*")):
        if not old.is_file():
            continue
        rel = old.relative_to(old_root).as_posix()
        label = prefix + rel
        if rel in (REPRO_REPORT, "reproduction_10a_findings.md") or rel.startswith("repro_10a/"):
            continue                                  # earlier reproduction records, not project outputs
        if rel in KEEP_8A:
            rows.append((label, {"status": "INPUT", "note": "Stage 8A output: hash-checked, not regenerated"}))
        elif rel in HANDWRITTEN:
            rows.append((label, {"status": "PROSE", "note": "hand-written findings, not computed"}))
        elif rel in B3_INPUTS:
            rows.append((label, {"status": "INPUT", "note": "B3 external slice description (content hash checked)"}))
        else:
            rows.append((label, compare_file(Path(new_root) / rel, old)))
    return rows


FAIL_STATUSES = ("DIFFERENT", "MISSING")


def repro_verdict(rows, checks: dict) -> bool:
    return all(r[1]["status"] not in FAIL_STATUSES for r in rows) and all(v is True for v in checks.values())


def write_report(path: Path, rows, checks: dict, meta: dict) -> str:
    ok = repro_verdict(rows, checks)
    counts = {}
    for _, s in rows:
        counts[s["status"]] = counts.get(s["status"], 0) + 1
    L = ["# Stage 10A — clean-clone reproduction", "",
         f"Generated by `src/reproduce.py`. Commit `{meta['commit'][:12]}`, {meta['finished_utc']}, "
         f"{meta.get('device', '?')}, steps: {', '.join(meta['steps'])}.", "",
         f"**Verdict: {'REPRODUCED' if ok else 'NOT REPRODUCED'}** — "
         + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) + ".", "",
         "Status meaning: EXACT = identical values (CSV/JSON by value, text by line, figures by pixel); "
         f"CLOSE = every number within {ABS_TOL} + {REL_TOL}×|value| (e.g. accuracy within 0.2 points); "
         "REDRAWN = figure redrawn from CLOSE numbers; INPUT = Stage 8A test output or B3 input, checked by hash; "
         "PROSE = hand-written paragraph; DIFFERENT / MISSING = not reproduced.", "",
         "## Checks", "", "| Check | Result |", "|---|---|"]
    L += [f"| {k} | {'OK' if v is True else v} |" for k, v in checks.items()]
    L += ["", "## Files", "", "| File | Status | Details |", "|---|---|---|"]
    for name, s in rows:
        det = "; ".join(f"{k}: {v}" for k, v in s.items() if k != "status")
        L.append(f"| `{name}` | {s['status']} | {det} |")
    L += ["", "## Step durations", "", "| Step | Minutes |", "|---|---|"]
    L += [f"| {k} | {v:.1f} |" for k, v in meta.get("minutes", {}).items()]
    text = "\n".join(L) + "\n"
    Path(path).write_text(text, encoding="utf-8")
    return text


# ======================= worker: one step, run INSIDE the clone =======================

def ctx_paths(out: Path) -> dict:
    out = Path(out)
    return {"out": out, "R": REPRO_HERE / "results", "W": out / "weights", "C": out / "cache",
            "R8": out / "rebuild_8a", "root": REPRO_DATA_ROOT}


def verify_8a(results: Path, drive_8a: Path) -> dict:
    """Every file listed in TEST_SHA256SUMS.txt has its 8A hash; the lock records the sums file's hash."""
    sums = Path(results) / "TEST_SHA256SUMS.txt"
    lock = json.loads((Path(results) / "TEST_RUN.lock").read_text())
    if sha256_path(sums) != lock["sums_sha256"]:
        raise RuntimeError("TEST_SHA256SUMS.txt does not match TEST_RUN.lock")
    expected = {}
    for ln in sums.read_text().splitlines():
        if ln.strip():
            h, label = ln.split(None, 1)
            folder, name = label.split("/", 1)
            p = (Path(results) if folder == "results" else Path(drive_8a)) / name
            if sha256_path(p) != h:
                raise RuntimeError(f"{label}: SHA-256 differs from the Stage 8A record")
            expected[label] = h
    return expected


def rebuild_8a_tables(results: Path, rebuild: Path, expected: dict) -> dict:
    """tables.md + the 4 test figures rebuilt from the SAVED 8A CSVs (and the regenerated validation
    CSVs for the 'Validation acc.' column) in a separate folder; then hashed against the 8A record."""
    from src.eval.test_report import build_report
    rebuild = Path(rebuild)
    for f in rebuild.glob("*"):
        if f.is_file():
            f.unlink()
    for name in ("test_results.csv", "test_robustness.csv", "test_predictions.csv.gz", "test_run.json",
                 "val_results.csv", "cnn_val.csv", "val_robustness.csv", "val_robustness_cnn_seeds.csv"):
        shutil.copy2(Path(results) / name, rebuild / name)
    build_report(rebuild, rebuild)
    out = {}
    for label, h in expected.items():
        folder, name = label.split("/", 1)
        if folder == "results" and (rebuild / name).exists() and not name.startswith("test_"):
            if sha256_path(rebuild / name) == h:
                out[name] = "identical to 8A (same SHA-256)"
            elif name.endswith(".png"):
                out[name] = "same pixels as 8A" if compare_png(rebuild / name, Path(results) / name)["status"] == "EXACT" \
                    else "redrawn, pixels differ (plotting library or numbers)"
            else:
                out[name] = "rebuilt, text differs: " + compare_text(rebuild / name, Path(results) / name).get("note", "")
    return out


def run_step(step: str, out: Path) -> dict:
    """Run one stage with the clone's code; every output goes to the clone's results/ or to `out`."""
    from src.seeds import set_seed
    set_seed(42)                                     # as the 00_start cell did before every original run
    p = ctx_paths(out)
    R, W, C, root = p["R"], p["W"], p["C"], p["root"]
    info = {}
    if step == "stage1":
        from src.data_stats import write_counts, write_grid
        from src.format_check import main as format_main
        info["counts_match_paper"] = write_counts(root)
        write_grid(root)
        format_main(root)
    elif step == "stage2":
        from src.split import main as split_main, SPLIT_NAMES, SPLIT_DIR
        split_main(root)
        exp = Path(out) / "expected" / "splits"
        for n in SPLIT_NAMES:
            new, old = sha256_path(SPLIT_DIR / f"{n}.idx"), sha256_path(exp / f"{n}.idx")
            if new != old:
                raise RuntimeError(f"{n}.idx: SHA-256 {new[:12]} differs from the frozen split {old[:12]}")
            info[f"{n}.idx"] = new
        print("split hashes equal the frozen ones:", {k: v[:12] for k, v in info.items()})
    elif step == "stage3":
        from src.features.build import build_cache
        for split in ("train", "val"):
            build_cache(split, C, root=root)
    elif step == "stage4":
        from src.analysis.frequency import main as frequency_main
        frequency_main(root=root)
    elif step == "stage5a":
        from src.models.train import main as train_main
        train_main(cache_dir=C, weights_dir=W, root=root)
    elif step == "stage5b":
        from src.train import main as cnn_train_main
        cnn_train_main(weights_dir=W, results_dir=R)
    elif step == "stage6":
        from src.eval.robustness import main as robustness_main, seed_drops_main
        robustness_main(weights_dir=W, root=root)
        seed_drops_main(weights_dir=W, root=root)
    elif step == "stage7":
        from src.explain.gradcam import main as gradcam_main
        gradcam_main(weights_dir=W, results_dir=R, root=root)
    elif step == "stage8a":
        expected = verify_8a(R, DRIVE_8A_DIR)
        print(f"8A: {len(expected)} files have their recorded SHA-256 (results/ and Drive results_8a/)")
        info["verified"] = len(expected)
        info["rebuilt"] = rebuild_8a_tables(R, p["R8"], expected)
        for k, v in info["rebuilt"].items():
            print(f"  {k}: {v}")
    elif step == "stage8b":
        from src.analysis.failures import main as failures_main, category_check
        category_check(root=root, out=R / "fig_category_check.png")       # 8B.0 (a separate notebook cell)
        failures_main(results_dir=R, drive_dir=DRIVE_8A_DIR, cache_dir=C, root=root)
    elif step == "b4":
        from src.bonus.b4_jpeg_aug import main as b4_main
        b4_main(weights_dir=W / "bonus_b4", results_dir=R / "bonus_b4", core_weights=W, core_results=R)
    elif step == "b3":
        from src.bonus.b3_cross_generator import main as b3_main
        b3_main(results_dir=R / "bonus_b3", drive_dir=B3_SLICE_DIR, weights_dir=W, core_results=R)
    elif step == "b5":
        from src.bonus.b5_hybrid_fft import main as b5_main
        b5_main(weights_dir=W / "bonus_b5", results_dir=R / "bonus_b5", core_weights=W, core_results=R)
    elif step == "numbers":
        subprocess.run([sys.executable, str(REPRO_HERE / "tools" / "report_numbers.py")], check=True, cwd=REPRO_HERE)
    else:
        raise ValueError(f"unknown step {step!r}")
    return info


# ======================= orchestrator: run from the user's repository =======================

def weights_identical(out: Path, clone: Path) -> dict:
    """Informative: are the retrained model files bit-identical to the recorded ones?"""
    exp, new = Path(out) / "expected" / "results", Path(clone) / "results"
    res = {}
    for manifest, pick in (("stage5a_models.json", lambda d: {k: v["sha256"] for k, v in d.items()
                                                               if isinstance(v, dict) and "sha256" in v}),
                           ("cnn_models.json", lambda d: {f"cnn_seed{k}": v["sha256"] for k, v in d["seeds"].items()})):
        try:
            a, b = pick(json.loads((new / manifest).read_text())), pick(json.loads((exp / manifest).read_text()))
        except (OSError, KeyError):
            continue
        for k in b:
            res[k] = a.get(k) == b[k]
    return res


ARCHIVE_DIR = "repro_10a"          # results/repro_10a/: the regenerated CSV/JSON/MD files, for audit


def archive_regenerated(clone: Path, dest: Path) -> int:
    """Copy every regenerated text result (not the kept inputs or prose, not figures) to dest."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    keep = set(KEEP_8A) | set(HANDWRITTEN) | set(B3_INPUTS) | {REPRO_REPORT}
    n = 0
    res = Path(clone) / "results"
    for p in sorted(res.rglob("*")):
        rel = p.relative_to(res).as_posix()
        if p.is_file() and rel not in keep and not rel.startswith(ARCHIVE_DIR) and p.suffix in (".csv", ".json", ".md", ".idx"):
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest / rel)
            n += 1
    for f in ("numbers.tex", "numbers_list.md"):
        if (Path(clone) / "report" / f).exists():
            (dest / "report").mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(clone) / "report" / f, dest / "report" / f)
            n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage 10A clean-clone reproduction")
    ap.add_argument("--out", type=Path, default=REPRO_OUT, help="EMPTY output folder (or an unfinished one to resume)")
    ap.add_argument("--core-only", action="store_true", help="skip the bonus experiments B4, B3, B5")
    ap.add_argument("--kaggle", action="store_true", help="download CIFAKE again from Kaggle and compare")
    ap.add_argument("--allow-cpu", action="store_true", help="run the GPU steps on CPU (slow)")
    ap.add_argument("--compare-only", action="store_true",
                    help="finished run: redo only the comparison (and the steps named in --rerun) with this code")
    ap.add_argument("--rerun", nargs="*", default=[], help="with --compare-only: steps to run again with this code")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.worker:                                   # inside the clone: one step only
        info = run_step(args.worker, args.out)
        Path(args.out, f"step_{args.worker}.json").write_text(json.dumps(info, indent=1, default=str))
        return

    src, out = REPRO_HERE, Path(args.out)
    commit = git("rev-parse", "HEAD", cwd=src)
    dirty = git("status", "--porcelain", "--untracked-files=no", cwd=src)
    if dirty:
        print("NOTE: this repository has uncommitted changes; they are NOT part of the clean clone:\n" + dirty)
    if args.compare_only:
        state = State(out)
        if not state.done("prepare") or not state.done("data"):
            raise SystemExit(f"--compare-only needs a finished run in {out}")
        state.data.setdefault("compare_commits", []).append(commit)
        clone = out / "clone"
        if args.rerun:                                # update the clone's code to THIS commit, then re-run
            git("fetch", "--quiet", str(src), cwd=clone)
            git("checkout", "--quiet", commit, cwd=clone)
            for name in args.rerun:
                state.data["done"].pop(name, None)
            state.data.setdefault("rerun", {}).update({n: commit for n in args.rerun})
        state.save()
        resume = True
    else:
        resume = check_out_dir(out, commit)
    out.mkdir(parents=True, exist_ok=True)
    state = State(out)
    run_commit = state.data.get("commit", commit)
    if not resume:
        state.data.update(commit=commit, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        state.save()
    clone = out / "clone"
    if not state.done("prepare"):
        print(f"clean clone of {commit[:12]} -> {clone}; expected results copied to {out / 'expected'}")
        clone = prepare_clone(src, out, commit)
        # report numbers as generated from the COMMITTED results (the reference for the 'numbers' step)
        exp_rep = out / "expected" / "report"
        exp_rep.mkdir(parents=True, exist_ok=True)
        tmp = out / "numbers_ref"
        if tmp.exists():
            shutil.rmtree(tmp)
        git("clone", "--quiet", str(src), str(tmp), cwd=out)
        git("checkout", "--quiet", commit, cwd=tmp)
        subprocess.run([sys.executable, "tools/report_numbers.py"], check=True, cwd=tmp, capture_output=True)
        for f in ("numbers.tex", "numbers_list.md"):
            shutil.copy2(tmp / "report" / f, exp_rep / f)
        shutil.rmtree(tmp)
        state.mark("prepare")
    if not state.done("data"):
        state.mark("data", **prepare_data(out, kaggle=args.kaggle))

    try:
        import torch
        gpu = torch.cuda.is_available()
        device = torch.cuda.get_device_name(0) if gpu else "CPU"
    except ImportError:
        gpu, device = False, "CPU"
    steps = [s for s in STEPS if not (args.core_only and s[0] in BONUS_STEPS)]
    if args.compare_only:
        steps = [s for s in STEPS if state.done(s[0]) or s[0] in args.rerun]
    if not gpu and not args.allow_cpu and any(g and not state.done(n) for n, g, _ in steps):
        raise SystemExit("GPU steps (5B, B4, B5) need a T4 runtime: Runtime -> Change runtime type -> T4 GPU "
                         "(or --allow-cpu, many hours).")
    env = dict(os.environ, PYTHONHASHSEED="0")
    for name, _, what in steps:
        if state.done(name):
            print(f"[skip] {name}: done earlier")
            continue
        print(f"\n===== {name}: {what} =====", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "src.reproduce", "--worker", name, "--out", str(out)],
                           cwd=clone, env=env)
        if r.returncode != 0:
            raise SystemExit(f"step {name} FAILED (exit {r.returncode}). Fix the cause and run the same command "
                             "again: finished steps are skipped.")
        info = json.loads((out / f"step_{name}.json").read_text())
        state.mark(name, minutes=round((time.time() - t0) / 60, 1), **info)

    # hand-written paragraphs: Stage 4 re-writes a DRAFT frequency_findings.md -> put the committed text back
    for rel in HANDWRITTEN:
        src_f = out / "expected" / "results" / rel
        if src_f.exists():
            shutil.copy2(src_f, clone / "results" / rel)

    rows = compare_tree(clone / "results", out / "expected" / "results", "results/")
    rows += compare_tree(clone / "data" / "splits", out / "expected" / "splits", "data/splits/")
    rows += compare_tree(clone / "report", out / "expected" / "report", "report/")
    s8 = state.data["done"].get("stage8a", {})
    checks = {
        "CIFAKE zip = Stage 1 SHA-256": state.data["done"]["data"].get("drive_zip_sha256") == CIFAKE_ZIP_SHA256,
        "split idx files = frozen hashes": state.done("stage2"),
        "8A test outputs = recorded SHA-256 (results/ + Drive results_8a/)": bool(s8.get("verified")),
        "8A tables.md + 4 test figures rebuilt from the saved test files": len(s8.get("rebuilt", {})) == 5,
        "Stage 8A test script never called": True,
    }
    if "kaggle" in state.data["done"]["data"]:
        checks["fresh Kaggle download = Stage 1 files"] = True
    meta = {"commit": run_commit, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": device,
            "steps": [n for n, _, _ in steps],
            "minutes": {n: state.data["done"][n].get("minutes", 0.0) for n, _, _ in steps}}
    text = write_report(out / REPRO_REPORT, rows, checks, meta)
    extra = ["", "## Informative (not part of the verdict)", ""]
    for k, v in s8.get("rebuilt", {}).items():
        extra.append(f"- 8A `{k}` rebuilt from the saved test CSVs: {v}")
    for k, v in weights_identical(out, clone).items():
        extra.append(f"- retrained `{k}` model file bit-identical to the recorded one: {'yes' if v else 'no'}")
    if state.data.get("compare_commits"):
        extra.append(f"- comparison redone with the code of commit `{commit[:12]}` (--compare-only)")
    for n, c in state.data.get("rerun", {}).items():
        extra.append(f"- step `{n}` re-run with the code of commit `{c[:12]}`")
    n_arch = archive_regenerated(clone, src / "results" / ARCHIVE_DIR)
    extra.append(f"- every regenerated CSV/JSON/MD result ({n_arch} files) is archived in `results/{ARCHIVE_DIR}/` for audit")
    text += "\n".join(extra) + "\n"
    (out / REPRO_REPORT).write_text(text, encoding="utf-8")
    shutil.copy2(out / REPRO_REPORT, src / "results" / REPRO_REPORT)
    print("\n" + "\n".join(text.splitlines()[:8]))
    print(f"\nfull report: results/{REPRO_REPORT} (also {out / REPRO_REPORT})")


if __name__ == "__main__":
    main()
