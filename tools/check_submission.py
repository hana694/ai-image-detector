"""Stage 12.4: check the submission checklist (README "Submission checklist") item by item.

Run on Colab after the start cell (00_start.ipynb), from the repo root:
    python tools/check_submission.py            # everything, including the test suite
    python tools/check_submission.py --skip-pytest
    python tools/check_submission.py --final    # before signing off: unticked README boxes are FAIL, not WARN

Prints one PASS / WARN / FAIL line per item; exits with 1 if anything FAILs.
  PASS = checked and fine.  WARN = could not be checked here, or a step that is done by people
  (run-throughs, drills, sign-off) is not ticked yet.  FAIL = something is wrong; fix it before submitting.

Reads files only. It never opens a CIFAKE image, never runs a model on the test set, and never
writes anything (the report numbers are regenerated in memory and compared, not saved).
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
SHARED = Path("/content/drive/MyDrive/ai-image-detector-shared")

REQUIRED_FILES = [
    "README.md", "HYPOTHESIS.md", "IMPLEMENTATION_LOG.md", "requirements.txt", "reproduce.sh", "app.py",
    "src/demo/app.py", "src/features/fft.py", "src/models/classical.py", "src/models/cnn.py", "src/attacks.py",
    "src/explain/gradcam.py", "src/eval/test_run.py", "tools/report_numbers.py", "tools/make_notebooks.py",
    "notebooks/00_start.ipynb", "notebooks/full_project.ipynb", "data/splits/train.idx", "data/splits/val.idx",
    "data/splits/test.idx", "results/tables.md", "results/test_results.csv", "results/test_robustness.csv",
    "results/reproduction_10a.md", "slides/CIFAKE_slides.pptx", "docs/viva_question_bank.md",
    "docs/stage12_viva_notes.md",
]
VIVA_NOTES = ["stage1", "stage2", "stage3", "stage4", "stage5a", "stage5b", "stage6", "stage6_6", "stage7",
              "stage8a", "stage8b", "bonus_b4", "bonus_b3", "bonus_b5", "stage9", "stage10a", "stage10b",
              "stage10c", "stage11", "stage12"]
PAPER_DOI = "10.1109/ACCESS.2024.3356122"
N_SLIDES = 11

results = []


def check(area: str, item: str, status, detail: str = "") -> str:
    """status: True -> PASS, False -> FAIL, or the string 'WARN'."""
    s = status if isinstance(status, str) else ("PASS" if status else "FAIL")
    results.append((area, item, s, detail))
    print(f"  {s:4s}  [{area}] {item}" + (f"  ({detail})" if detail else ""), flush=True)
    return s


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)


# ----------------------------------------------------------------------------------- code
def check_files(repo: Path = REPO):
    missing = [r for r in REQUIRED_FILES if not (repo / r).exists()]
    check("code", f"{len(REQUIRED_FILES)} key files present", not missing,
          "missing: " + ", ".join(missing) if missing else "")


def readme_split_hashes(readme: str) -> dict:
    """{'data/splits/train.idx': sha, ...} from the README 'Split hashes' table."""
    return dict(re.findall(r"\|\s*(data/splits/\w+\.idx)\s*\|\s*\d+\s*\|\s*`([0-9a-f]{64})`", readme))


def check_split_hashes(repo: Path = REPO):
    expected = readme_split_hashes((repo / "README.md").read_text())
    bad = [f for f, h in expected.items() if not (repo / f).exists() or sha256(repo / f) != h]
    check("code", "split files match the README hashes", len(expected) == 3 and not bad,
          f"{len(expected)} hashes in README" + (", differ: " + ", ".join(bad) if bad else ""))


def check_git():
    st = run_git("status", "--porcelain")
    if st.returncode != 0:
        check("code", "git working tree", "WARN", "not a git repository here")
        return
    dirty = [ln for ln in st.stdout.splitlines() if ln.strip()]
    check("code", "git working tree clean (everything committed)", not dirty,
          f"{len(dirty)} uncommitted: " + ", ".join(ln[3:] for ln in dirty[:5]) if dirty else "")
    fetch = run_git("fetch", "-q", "origin")
    head = run_git("rev-parse", "HEAD").stdout.strip()
    up = run_git("rev-parse", "@{u}")
    if fetch.returncode != 0 or up.returncode != 0:
        check("code", "HEAD pushed to GitHub", "WARN", "could not fetch origin; push status not checked")
        return
    check("code", "HEAD pushed to GitHub", head == up.stdout.strip(),
          f"HEAD {head[:7]}, origin {up.stdout.strip()[:7]}")


def check_pytest():
    r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=REPO, capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    check("code", "test suite passes", r.returncode == 0, last)


# ----------------------------------------------------------------------------------- test set
def check_test_lock(results_dir: Path, drive_8a: Path):
    lock_path, sums_path = results_dir / "TEST_RUN.lock", results_dir / "TEST_SHA256SUMS.txt"
    if not (lock_path.exists() and sums_path.exists()):
        check("test set", "TEST_RUN.lock and TEST_SHA256SUMS.txt present", False)
        return
    lock = json.loads(lock_path.read_text())
    check("test set", "sums file matches the lock (single 8A run)", sha256(sums_path) == lock.get("sums_sha256"),
          f"8A commit {lock.get('commit', '?')[:7]}")
    bad, drive_missing, n_ok = [], [], 0
    for ln in sums_path.read_text().splitlines():
        if not ln.strip():
            continue
        h, label = ln.split(None, 1)
        folder, name = label.split("/", 1)
        p = (results_dir if folder == "results" else drive_8a) / name
        if not p.exists():
            (drive_missing if folder != "results" else bad).append(label)
        elif sha256(p) != h:
            bad.append(label)
        else:
            n_ok += 1
    check("test set", "8A result files unchanged since the test run", not bad,
          f"{n_ok} files match" + (", differ/missing: " + ", ".join(bad) if bad else ""))
    if drive_missing:
        check("test set", "8A Drive files (results_8a/)", "WARN",
              f"{len(drive_missing)} not found here (Drive not mounted?); not checked")


# ----------------------------------------------------------------------------------- report
def check_report(repo: Path = REPO):
    rep = repo / "report"
    main = (rep / "report.tex").read_text()
    inputs = re.findall(r"^\s*\\input\{([^}]*)\}", main, flags=re.M)
    missing = [i for i in inputs if not (rep / f"{i}.tex").exists()]
    check("report", f"report.tex and its {len(inputs)} input files present", bool(inputs) and not missing,
          "missing: " + ", ".join(missing) if missing else "")
    from tools.report_numbers import collect
    keys = {k for k, _, _ in collect()}
    used = set()
    for i in inputs + ["report"]:
        f = rep / f"{i}.tex" if i != "report" else rep / "report.tex"
        text = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in f.read_text().splitlines())
        used |= set(re.findall(r"\\RN\{([^}]*)\}", text))
    lost = sorted(used - keys)
    check("report", f"all {len(used)} numbers used in the report exist", not lost,
          "missing: " + ", ".join(lost[:5]) if lost else "")
    pdf = rep / "report.pdf"
    check("report", "report/report.pdf present (the PDF to submit)", True if pdf.exists() else "WARN",
          f"{pdf.stat().st_size // 1024} KB" if pdf.exists() else "compile on Overleaf and add it")


# ----------------------------------------------------------------------------------- demo
def check_demo(results_dir: Path, weights_dir: Path):
    m5a = json.loads((results_dir / "stage5a_models.json").read_text())
    cnn = json.loads((results_dir / "cnn_models.json").read_text())
    ref = cnn["seeds"][str(cnn["reference_seed"])]
    files = {"baseline": (m5a["baseline"]["file"], m5a["baseline"]["sha256"]),
             "svm": (m5a["svm"]["file"], m5a["svm"]["sha256"]),
             "cnn_reference": (ref["file"], ref["sha256"])}
    if not weights_dir.exists():
        check("demo", "demo model weights (Drive)", "WARN", f"{weights_dir} not found; Drive not mounted?")
        return
    bad = [n for n, (f, h) in files.items() if not (weights_dir / f).exists() or sha256(weights_dir / f) != h]
    check("demo", "the 3 demo models in Drive match their recorded SHA-256", not bad,
          "differ/missing: " + ", ".join(bad) if bad else "baseline, svm, cnn_reference")


# ----------------------------------------------------------------------------------- slides, paper, docs
def check_slides(repo: Path = REPO):
    p = repo / "slides" / "CIFAKE_slides.pptx"
    try:
        with zipfile.ZipFile(p) as z:
            n = len([f for f in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", f)])
    except (FileNotFoundError, zipfile.BadZipFile) as e:
        check("slides", "slides/CIFAKE_slides.pptx opens", False, str(e))
        return
    check("slides", f"slides/CIFAKE_slides.pptx has {N_SLIDES} slides", n == N_SLIDES, f"{n} slides")


def check_paper(repo: Path = REPO):
    readme = (repo / "README.md").read_text()
    check("paper", "README cites the reproduced paper (DOI)", PAPER_DOI in readme)
    pdfs = sorted((repo / "paper").glob("*.pdf")) if (repo / "paper").exists() else []
    check("paper", "paper PDF", True if pdfs else "WARN",
          pdfs[0].name if pdfs else "not in the repo; submit it with the other deliverables")


def check_docs(repo: Path = REPO):
    missing = [n for n in VIVA_NOTES if not (repo / "docs" / f"{n}_viva_notes.md").exists()]
    check("docs", f"viva notes for all {len(VIVA_NOTES)} stages", not missing,
          "missing: " + ", ".join(missing) if missing else "")
    log = (repo / "IMPLEMENTATION_LOG.md").read_text()
    open_lines = [ln.strip("- ").strip()[:60] for ln in log.splitlines() if "(fill in)" in ln]
    check("docs", "IMPLEMENTATION_LOG has no '(fill in)' left", True if not open_lines else "WARN",
          f"{len(open_lines)} left: " + " | ".join(open_lines[:3]) if open_lines else "")


def readme_checklist(readme: str):
    """(ticked, unticked item texts) of the README 'Submission checklist' section."""
    m = re.search(r"^## Submission checklist.*?(?=^## )", readme, flags=re.S | re.M)
    if not m:
        return None
    ticked, unticked = 0, []
    for ln in m.group(0).splitlines():
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if cells and cells[0] == "[x]":
            ticked += 1
        elif cells and cells[0] == "[ ]":
            unticked.append(re.sub(r"\s+", " ", cells[1])[:50] if len(cells) > 1 else "?")
    return ticked, unticked


def check_checklist(repo: Path = REPO, final: bool = False):
    got = readme_checklist((repo / "README.md").read_text())
    if got is None:
        check("checklist", "README has a 'Submission checklist' section", False)
        return
    ticked, unticked = got
    status = True if not unticked else (False if final else "WARN")
    check("checklist", f"README checklist ticked ({ticked} of {ticked + len(unticked)})", status,
          "open: " + "; ".join(unticked) if unticked else "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-pytest", action="store_true")
    ap.add_argument("--final", action="store_true", help="unticked README boxes are FAIL")
    ap.add_argument("--shared", type=Path, default=SHARED)
    a = ap.parse_args(argv)
    results.clear()                      # a second call (e.g. in the notebook) starts from zero
    res = REPO / "results"
    print("Stage 12.4 submission check\n")
    check_files()
    check_split_hashes()
    check_git()
    if not a.skip_pytest:
        print("  ...  running the test suite (a few minutes)", flush=True)
        check_pytest()
    check_test_lock(res, a.shared / "results_8a")
    check_report()
    check_demo(res, a.shared / "weights")
    check_slides()
    check_paper()
    check_docs()
    check_checklist(final=a.final)
    n = {s: sum(1 for r in results if r[2] == s) for s in ("PASS", "WARN", "FAIL")}
    print(f"\n{n['PASS']} PASS, {n['WARN']} WARN, {n['FAIL']} FAIL")
    if n["FAIL"]:
        print("NOT READY: fix every FAIL line before submitting.")
        return 1
    print("ALL PASSED" + (" (read the WARN lines)" if n["WARN"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
