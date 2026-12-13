"""P2-5 (Habiba): checks for tools/report_numbers.py and the report sources.

1. The Stage 5B / 6.6 / 7 numbers are recomputed from the CSVs and must agree.
2. Every \\RN{key} in the 10B.1 section exists (no red ?? in Habiba's section);
   in 10B.2 only the test@... keys (Stage 8A) may still be missing.
3. Every \\cite key used in report/*.tex is defined in report/refs.bib.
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


def test_every_number_in_10B1_exists():
    missing = used_keys("sec_related_methods.tex") - set(numbers())
    assert not missing, missing


def test_10B2_only_misses_test_numbers():
    missing = used_keys("sec_experiments.tex") - set(numbers())
    assert all(k.startswith("test@") for k in missing), missing


def test_every_citation_is_in_refs_bib():
    bib = set(re.findall(r"@\w+\{([^,]+),", (REPO / "report" / "refs.bib").read_text()))
    cited = set()
    for tex in (REPO / "report").glob("*.tex"):
        for group in re.findall(r"\\cite\{([^}]*)\}", strip_comments(tex.read_text())):
            cited |= {c.strip() for c in group.split(",")}
    assert cited and not (cited - bib), cited - bib
