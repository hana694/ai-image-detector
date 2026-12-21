"""Stage 12: tools/check_submission.py (README checklist parsing, split hashes, 8A lock check, slides)."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from tools import check_submission as cs

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def clear_results():
    cs.results.clear()
    yield
    cs.results.clear()


def last_status():
    return cs.results[-1][2]


def test_readme_checklist_counts_ticks():
    text = ("## Submission checklist\n| | a | b |\n|---|---|---|\n| [x] | Done item | x |\n| [ ] | Open item | y |\n"
            "## Next\n| [ ] | not in the section | z |\n")
    ticked, unticked = cs.readme_checklist(text)
    assert ticked == 1 and unticked == ["Open item"]


def test_real_readme_has_checklist_with_all_pipeline_stages_and_deliverables():
    ticked, unticked = cs.readme_checklist((REPO / "README.md").read_text())
    assert ticked + len(unticked) == 19          # 9 pipeline stages + 4 deliverables + 6 presentation/submission
    assert ticked >= 13                          # pipeline stages and deliverables are done


def test_final_turns_unticked_into_fail(tmp_path):
    (tmp_path / "README.md").write_text("## Submission checklist\n| [ ] | Signed off | |\n## End\n")
    cs.check_checklist(tmp_path, final=False)
    assert last_status() == "WARN"
    cs.check_checklist(tmp_path, final=True)
    assert last_status() == "FAIL"


def test_split_hashes_in_readme_match_files():
    assert len(cs.readme_split_hashes((REPO / "README.md").read_text())) == 3
    cs.check_split_hashes(REPO)
    assert last_status() == "PASS"


def _lock_dir(tmp_path):
    res, drive = tmp_path / "results", tmp_path / "drive"
    res.mkdir(); drive.mkdir()
    (res / "a.csv").write_text("x\n")
    (drive / "b.npz").write_bytes(b"\x00\x01")
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sums = res / "TEST_SHA256SUMS.txt"
    sums.write_text(f"{h(res / 'a.csv')}  results/a.csv\n{h(drive / 'b.npz')}  results_8a/b.npz\n")
    (res / "TEST_RUN.lock").write_text(json.dumps({"commit": "abc1234", "sums_sha256": h(sums)}))
    return res, drive


def test_test_lock_passes_then_detects_a_changed_file(tmp_path):
    res, drive = _lock_dir(tmp_path)
    cs.check_test_lock(res, drive)
    assert [r[2] for r in cs.results] == ["PASS", "PASS"]
    cs.results.clear()
    (res / "a.csv").write_text("changed\n")
    cs.check_test_lock(res, drive)
    assert [r[2] for r in cs.results] == ["PASS", "FAIL"]


def test_test_lock_without_drive_is_warn_not_fail(tmp_path):
    res, drive = _lock_dir(tmp_path)
    shutil.rmtree(drive)
    cs.check_test_lock(res, drive)
    assert [r[2] for r in cs.results] == ["PASS", "PASS", "WARN"]


def test_real_test_lock_results_files_unchanged():
    cs.check_test_lock(REPO / "results", Path("/nonexistent-drive"))
    assert [r[2] for r in cs.results][:2] == ["PASS", "PASS"]


def test_slide_count(tmp_path):
    (tmp_path / "slides").mkdir()
    with zipfile.ZipFile(tmp_path / "slides" / "CIFAKE_slides.pptx", "w") as z:
        for i in range(1, cs.N_SLIDES + 1):
            z.writestr(f"ppt/slides/slide{i}.xml", "<x/>")
        z.writestr("ppt/slides/_rels/slide1.xml.rels", "<x/>")
    cs.check_slides(tmp_path)
    assert last_status() == "PASS"


def test_report_numbers_complete():
    cs.check_report(REPO)
    assert [r[2] for r in cs.results][:2] == ["PASS", "PASS"]
