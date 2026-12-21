"""P2-5 (Habiba): checks for tools/report_numbers.py and the report sources.

1. The Stage 5B / 6.6 / 7 numbers are recomputed from the CSVs and must agree.
2. Every \\RN{key} in the final report exists (no red ?? anywhere), report.tex includes
   every section once, and every \\ref has exactly one \\label (Stage 10C).
3. Every \\cite key used in report/*.tex is defined in report/refs.bib.
4. Stage 10B: the test-set, hypothesis, 8B, bonus and 10A numbers are recomputed
   from their result files and must agree.
"""
import csv
import importlib.util
import re
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("report_numbers", REPO / "tools" / "report_numbers.py")
rn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rn)


def numbers():
    return {k: v for k, v, _ in rn.collect()}


def rows(name):
    with open(REPO / "results" / name, newline="") as f:
        return list(csv.DictReader(f))


def test_keys_unique_and_cnn_numbers_match_csv():
    keys = [k for k, _, _ in rn.collect()]
    assert len(keys) == len(set(keys))
    nums = numbers()
    seeds = [r for r in rows("cnn_val.csv") if r["model"].startswith("cnn_seed")]
    accs = [100 * float(r["accuracy"]) for r in seeds]
    assert abs(float(nums["cnnval@mean@acc"]) - statistics.mean(accs)) < 0.01
    # the cnn_std row uses the sample std (n-1), like statistics.stdev
    assert abs(float(nums["cnnval@std@acc"]) - statistics.stdev(accs)) < 0.01
    assert nums["cnn@params"] == "155{,}777"


def test_seed_drops_and_hypothesis_margin():
    nums = numbers()
    q50 = [r for r in rows("val_robustness_cnn_seeds.csv") if r["attack"] == "jpeg_q50"]
    assert len(q50) == 3
    drops = [100 * float(r["acc_drop_vs_clean"]) for r in q50]
    assert nums["robseed@mean@jpeg_q50@drop"] == f"{statistics.mean(drops):.2f}"
    assert nums["robseed@std@jpeg_q50@drop"] == f"{statistics.stdev(drops):.2f}"
    svm = float(nums["rob@svm@jpeg_q50@drop"])
    assert abs(float(nums["hyp@val@q50@margin"]) - (svm - statistics.mean(drops))) < 0.011


def strip_comments(text):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines())


def used_keys(tex):
    text = strip_comments((REPO / "report" / tex).read_text())
    return set(re.findall(r"\\RN\{([^}]*)\}", text))


REPORT_PARTS = ["sec_intro.tex", "sec_related.tex", "sec_data.tex", "sec_methods.tex", "sec_experiments.tex",
                "sec_results.tex", "sec_failure.tex", "sec_bonus.tex", "sec_repro.tex", "sec_conclusion.tex"]


def test_report_includes_every_section_once():
    text = strip_comments((REPO / "report" / "report.tex").read_text())
    inputs = re.findall(r"\\input\{([^}]*)\}", text)
    assert inputs == ["numbers"] + [p[:-4] for p in REPORT_PARTS]
    on_disk = sorted(p.name for p in (REPO / "report").glob("sec_*.tex"))
    assert on_disk == sorted(REPORT_PARTS)


def test_every_number_in_the_report_exists():
    keys = set(numbers())
    for part in REPORT_PARTS + ["report.tex"]:
        missing = used_keys(part) - keys
        assert not missing, (part, missing)


def test_every_ref_has_a_label():
    text = "".join(strip_comments((REPO / "report" / p).read_text()) for p in REPORT_PARTS)
    labels = set(re.findall(r"\\label\{([^}]*)\}", text))
    refs = set(re.findall(r"\\ref\{([^}]*)\}", text))
    assert not refs - labels, refs - labels
    assert len(re.findall(r"\\label\{([^}]*)\}", text)) == len(labels)  # no duplicate label


def test_test_set_numbers_and_hypothesis_verdict():
    nums = numbers()
    res = {r["model"]: r for r in rows("test_results.csv")}
    assert nums["test@cnn@acc"] == f"{100 * float(res['cnn_mean']['accuracy']):.2f}"
    assert nums["test@svm@acc"] == f"{100 * float(res['svm_rbf_dip_features']['accuracy']):.2f}"
    q50 = {r["model"]: 100 * float(r["acc_drop_vs_clean"])
           for r in rows("test_robustness.csv") if r["attack"] == "jpeg_q50"}
    cnn = statistics.mean(q50[f"cnn_seed{i}"] for i in range(3))
    svm = q50["svm_rbf_dip_features"]
    assert abs(float(nums["hyp@test@margin"]) - (svm - cnn)) < 0.006
    assert nums["hyp@test@verdict"] == ("supported" if svm > cnn else "falsified")
    # the bootstrap interval is copied from the hashed 8A tables, not recomputed
    assert float(nums["hyp@test@cilo"]) < float(nums["hyp@test@cihi"])


def test_failure_bonus_and_reproduction_numbers():
    nums = numbers()
    groups = [r for r in rows("error_groups.csv") if r["model"] == "svm_rbf_dip_features"
              and r["error_type"] == "fake_called_real"]
    share = 100 * statistics.mean(int(r["flag_texture"]) for r in groups)
    assert nums["err@svm@f2r@texture@share"] == f"{share:.1f}"
    b4 = {(r["family"], r["variant"], r["attack"]): r for r in rows("bonus_b4/b4_summary.csv")}
    assert nums["b4@cnn@b4@jpeg_q50@drop"] == f"{100 * float(b4[('cnn', 'b4', 'jpeg_q50')]['drop_mean']):.2f}"
    b3 = {(r["model"], r["generator"]): r for r in rows("bonus_b3/b3_results.csv")}
    assert nums["b3@cnn@sd15@auc"] == f"{float(b3[('cnn_mean', 'sd15')]['auc_vs_real']):.2f}"
    assert nums["repro@verdict"] in ("reproduced", "not reproduced")
    # the verdict-line counts must add up to the per-file table of the same report
    text = (REPO / "results" / "reproduction_10a.md").read_text(encoding="utf-8")
    table = re.findall(r"^\| `[^`]+` \| ([A-Z]+) \|", text, flags=re.M)
    total = sum(int(v) for k, v in nums.items() if k.startswith("repro@") and k.count("@") == 1
                and k != "repro@verdict")
    assert total == len(table)


def test_every_citation_is_in_refs_bib():
    bib = set(re.findall(r"@\w+\{([^,]+),", (REPO / "report" / "refs.bib").read_text()))
    cited = set()
    for tex in (REPO / "report").glob("*.tex"):
        for group in re.findall(r"\\cite\{([^}]*)\}", strip_comments(tex.read_text())):
            cited |= {c.strip() for c in group.split(",")}
    assert cited and not (cited - bib), cited - bib
