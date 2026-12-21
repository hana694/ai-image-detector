"""Stage 10A: the reproduction harness (comparison, wipe, clean clone, 8A hash check, safety rules).
The stages themselves are not run here; they run in Colab with `bash reproduce.sh`."""
import csv
import gzip
import inspect
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src import reproduce as rp

REPO = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


# ---------------- comparison ----------------

def test_csv_exact_close_different(tmp_path):
    old = tmp_path / "old.csv"
    write_csv(old, [["model", "accuracy"], ["svm", "0.8967"], ["cnn", "0.50"]])
    same = tmp_path / "same.csv"
    write_csv(same, [["model", "accuracy"], ["svm", "0.8967"], ["cnn", "0.5"]])     # 0.5 == 0.50 by value
    close = tmp_path / "close.csv"
    write_csv(close, [["model", "accuracy"], ["svm", "0.8977"], ["cnn", "0.5"]])
    far = tmp_path / "far.csv"
    write_csv(far, [["model", "accuracy"], ["svm", "0.8500"], ["cnn", "0.5"]])
    text = tmp_path / "text.csv"
    write_csv(text, [["model", "accuracy"], ["baseline", "0.8967"], ["cnn", "0.5"]])
    assert rp.compare_csv(same, old)["status"] == "EXACT"
    assert rp.compare_csv(close, old)["status"] == "CLOSE"
    assert rp.compare_csv(far, old)["status"] == "DIFFERENT"
    assert rp.compare_csv(text, old)["status"] == "DIFFERENT"
    short = tmp_path / "short.csv"
    write_csv(short, [["model", "accuracy"], ["svm", "0.8967"]])
    assert "rows" in rp.compare_csv(short, old)["note"]


def test_csv_gz_and_inf(tmp_path):
    rows = [["attack", "psnr"], ["clean", "inf"], ["q50", "29.52"]]
    for name in ("a.csv.gz", "b.csv.gz"):
        with gzip.open(tmp_path / name, "wt", newline="") as f:
            csv.writer(f).writerows(rows)
    assert rp.compare_csv(tmp_path / "a.csv.gz", tmp_path / "b.csv.gz")["status"] == "EXACT"


def test_json_ignores_hashes_and_times(tmp_path):
    a = {"svm": {"C": 100, "sha256": "aaa", "val_acc": 0.8967}, "started_utc": "x"}
    b = {"svm": {"C": 100, "sha256": "bbb", "val_acc": 0.8967}, "started_utc": "y"}
    (tmp_path / "a.json").write_text(json.dumps(a))
    (tmp_path / "b.json").write_text(json.dumps(b))
    r = rp.compare_json(tmp_path / "a.json", tmp_path / "b.json")
    assert r["status"] == "EXACT" and r["volatile_keys_changed"] == 2
    b["svm"]["C"] = 10
    (tmp_path / "b.json").write_text(json.dumps(b))
    assert rp.compare_json(tmp_path / "a.json", tmp_path / "b.json")["status"] == "DIFFERENT"


def test_png_and_text(tmp_path):
    x = np.zeros((8, 8, 3), np.uint8)
    Image.fromarray(x).save(tmp_path / "a.png")
    Image.fromarray(x).save(tmp_path / "b.png", compress_level=1)     # same pixels, other bytes
    x[0, 0] = 255
    Image.fromarray(x).save(tmp_path / "c.png")
    assert rp.compare_png(tmp_path / "b.png", tmp_path / "a.png")["status"] == "EXACT"
    assert rp.compare_png(tmp_path / "c.png", tmp_path / "a.png")["status"] == "REDRAWN"
    (tmp_path / "a.md").write_text("x\ny\n")
    (tmp_path / "b.md").write_text("x\nz\n")
    assert rp.compare_text(tmp_path / "b.md", tmp_path / "a.md")["status"] == "DIFFERENT"
    assert rp.compare_file(tmp_path / "missing.csv", tmp_path / "a.md")["status"] == "MISSING"


def test_real_results_compare_equal_to_themselves():
    rows = rp.compare_tree(REPO / "results", REPO / "results", "results/")
    bad = [r for r in rows if r[1]["status"] not in ("EXACT", "INPUT", "PROSE")]
    assert rows and not bad, bad[:3]


def test_report_verdict(tmp_path):
    meta = {"commit": "abc" * 5, "finished_utc": "t", "steps": ["stage1"], "minutes": {"stage1": 1.0}}
    ok = rp.write_report(tmp_path / "r.md", [("a", {"status": "EXACT"}), ("b", {"status": "REDRAWN"})], {"c": True}, meta)
    assert "Verdict: REPRODUCED" in ok
    bad = rp.write_report(tmp_path / "r.md", [("a", {"status": "DIFFERENT"})], {"c": True}, meta)
    assert "NOT REPRODUCED" in bad
    assert "NOT REPRODUCED" in rp.write_report(tmp_path / "r.md", [("a", {"status": "EXACT"})], {"c": False}, meta)


# ---------------- what is kept, wiped and cloned ----------------

def test_keep_lists_cover_8a_and_exist():
    for ln in (REPO / "results" / "TEST_SHA256SUMS.txt").read_text().splitlines():
        if ln.startswith(tuple("0123456789abcdef")) and " results/" in ln:
            assert ln.split("results/", 1)[1] in rp.KEEP_8A, ln
    for rel in rp.KEEP_8A + rp.HANDWRITTEN + rp.B3_INPUTS:
        assert (REPO / "results" / rel).exists(), rel


def test_wipe_keeps_only_inputs_and_prose(tmp_path):
    res = tmp_path / "results"
    for rel in ["val_results.csv", "test_results.csv", "frequency_findings.md", "bonus_b4/b4_summary.csv",
                "bonus_b3/b3_manifest.json", "bonus_b3/b3_results.csv", "fig_jpeg_curve.png", "tables.md"]:
        (res / rel).parent.mkdir(parents=True, exist_ok=True)
        (res / rel).write_text("x")
    removed = rp.wipe_results(res)
    left = sorted(p.relative_to(res).as_posix() for p in res.rglob("*") if p.is_file())
    assert left == ["bonus_b3/b3_manifest.json", "frequency_findings.md", "tables.md", "test_results.csv"]
    assert "val_results.csv" in removed and "bonus_b4/b4_summary.csv" in removed


def make_repo(tmp_path):
    src = tmp_path / "src_repo"
    (src / "results").mkdir(parents=True)
    (src / "data" / "splits").mkdir(parents=True)
    (src / "results" / "val_results.csv").write_text("model,accuracy\nsvm,0.9\n")
    (src / "results" / "test_results.csv").write_text("model,accuracy\nsvm,0.89\n")
    (src / "data" / "splits" / "val.idx").write_text("train/REAL/a.jpg\t0\n")
    (src / "uncommitted.txt").write_text("x")
    for cmd in (["init", "-q"], ["add", "results", "data"], ["-c", "user.name=t", "-c", "user.email=t@t",
                                                              "commit", "-q", "-m", "x"]):
        subprocess.run(["git", *cmd], cwd=src, check=True)
    return src, rp.git("rev-parse", "HEAD", cwd=src)


def test_clean_clone_wipes_and_keeps_expected(tmp_path):
    src, commit = make_repo(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    clone = rp.prepare_clone(src, out, commit)
    assert (out / "expected" / "results" / "val_results.csv").exists()
    assert (out / "expected" / "splits" / "val.idx").exists()
    assert not (clone / "results" / "val_results.csv").exists()          # regenerated later, never reused
    assert (clone / "results" / "test_results.csv").exists()             # 8A input, kept
    assert not list((clone / "data" / "splits").glob("*.idx"))
    assert not (clone / "uncommitted.txt").exists()                      # only committed files
    for d in ("weights", "cache", "rebuild_8a"):
        assert (out / d).is_dir() and not any((out / d).iterdir())


def test_output_folder_rules(tmp_path):
    out = tmp_path / "o"
    assert rp.check_out_dir(out, "c1") is False                          # does not exist yet
    out.mkdir()
    assert rp.check_out_dir(out, "c1") is False                          # empty
    (out / "old.txt").write_text("x")
    with pytest.raises(SystemExit, match="not empty"):
        rp.check_out_dir(out, "c1")
    (out / "state.json").write_text(json.dumps({"commit": "c1", "done": {}}))
    assert rp.check_out_dir(out, "c1") is True                           # resume the same commit
    with pytest.raises(SystemExit, match="another|holds"):
        rp.check_out_dir(out, "c2")


def test_state_resume(tmp_path):
    s = rp.State(tmp_path)
    s.mark("stage1", minutes=1.0)
    assert rp.State(tmp_path).done("stage1") and not rp.State(tmp_path).done("stage2")


# ---------------- 8A: verified by hash, never re-run ----------------

def test_verify_8a(tmp_path):
    res, drive = tmp_path / "results", tmp_path / "drive"
    res.mkdir(), drive.mkdir()
    (res / "test_results.csv").write_text("a\n")
    (drive / "test_explain.npz").write_bytes(b"npz")
    sums = (f"{rp.sha256_path(res / 'test_results.csv')}  results/test_results.csv\n"
            f"{rp.sha256_path(drive / 'test_explain.npz')}  results_8a/test_explain.npz\n")
    (res / "TEST_SHA256SUMS.txt").write_text(sums)
    (res / "TEST_RUN.lock").write_text(json.dumps({"sums_sha256": rp.sha256_path(res / "TEST_SHA256SUMS.txt")}))
    assert len(rp.verify_8a(res, drive)) == 2
    (drive / "test_explain.npz").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="differs"):
        rp.verify_8a(res, drive)


def test_real_8a_files_verify():
    sums = (REPO / "results" / "TEST_SHA256SUMS.txt").read_text().splitlines()
    for ln in sums:
        h, label = ln.split(None, 1)
        if label.startswith("results/"):
            assert rp.sha256_path(REPO / label) == h, label
    lock = json.loads((REPO / "results" / "TEST_RUN.lock").read_text())
    assert rp.sha256_path(REPO / "results" / "TEST_SHA256SUMS.txt") == lock["sums_sha256"]


def test_steps_never_touch_test_or_real_weights():
    src = inspect.getsource(rp.run_step)
    assert "test_run" not in src and "allow_test" not in src            # the 8A script is never called
    assert "WEIGHTS_DIR" not in src and "CACHE_DIR" not in src         # only the new, empty folders
    names = [s[0] for s in rp.STEPS]
    assert names.index("stage5a") < names.index("stage6") < names.index("stage8a") < names.index("stage8b")
    assert names.index("stage5b") < names.index("stage6") and names[-1] == "numbers"
    assert {n for n, gpu, _ in rp.STEPS if gpu} == {"stage5b", "b4", "b5"}
    with pytest.raises(ValueError):
        rp.run_step("nonsense", Path("/tmp"))


# ---------------- data ----------------

def test_prepare_data_checks_zip_and_count(tmp_path, monkeypatch):
    z = tmp_path / "cifake.zip"
    with zipfile.ZipFile(z, "w") as f:
        for i in range(3):
            f.writestr(f"train/REAL/{i}.jpg", b"x" * i)
    monkeypatch.setattr(rp, "CIFAKE_ZIP_SHA256", rp.sha256_path(z))
    monkeypatch.setattr(rp, "N_CIFAKE_FILES", 3)
    info = rp.prepare_data(tmp_path, zip_path=z, data_root=tmp_path / "data", log=lambda *a, **k: None)
    assert info["n_files"] == 3
    monkeypatch.setattr(rp, "CIFAKE_ZIP_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="differs"):
        rp.prepare_data(tmp_path, zip_path=z, data_root=tmp_path / "data", log=lambda *a, **k: None)
    assert rp.zip_members(z) == {f"train/REAL/{i}.jpg": (i, rp.zipfile.ZipFile(z).getinfo(f"train/REAL/{i}.jpg").CRC)
                                 for i in range(3)}


def test_timing_columns_are_listed_not_judged(tmp_path):
    write_csv(tmp_path / "a.csv", [["C", "val_acc", "fit_seconds"], ["100", "0.8967", "8.2"]])
    write_csv(tmp_path / "b.csv", [["C", "val_acc", "fit_seconds"], ["100", "0.8967", "13.3"]])
    r = rp.compare_csv(tmp_path / "a.csv", tmp_path / "b.csv")
    assert r["status"] == "EXACT" and r["timing_cells_changed"] == 1


def test_archive_and_records_skipped(tmp_path):
    clone = tmp_path / "clone"
    for rel in ["val_results.csv", "test_results.csv", "fig_x.png", "bonus_b4/b4_summary.md", "frequency_findings.md"]:
        (clone / "results" / rel).parent.mkdir(parents=True, exist_ok=True)
        (clone / "results" / rel).write_text("x")
    n = rp.archive_regenerated(clone, tmp_path / "arch")
    got = sorted(p.relative_to(tmp_path / "arch").as_posix() for p in (tmp_path / "arch").rglob("*") if p.is_file())
    assert n == 2 and got == ["bonus_b4/b4_summary.md", "val_results.csv"]
    old = tmp_path / "old"
    (old / "repro_10a").mkdir(parents=True)
    (old / "repro_10a" / "x.csv").write_text("a\n")
    (old / rp.REPRO_REPORT).write_text("r")
    assert rp.compare_tree(tmp_path / "new", old) == []
