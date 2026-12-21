"""Stage 10B: turn the result files into LaTeX number macros, so no number in the report
is ever typed by hand (guide: "Avoid: retyping numbers"; "every number cites a file").

Reads results/*.csv + results/stage5a_models.json (+ cnn_models.json from Stage 5B) and writes
  report/numbers.tex      \\RN{key} -> value, one definition per number
  report/numbers_list.md  every key with its value and the file (and row) it came from

In the LaTeX source write e.g.  \\RN{val@svm@acc}\\%  or  \\RN{rob@svm@jpeg_q50@drop}.
A key that does not exist yet (e.g. test numbers before Stage 8A) prints a red "??",
so a missing number can never be overlooked.

Re-run after every stage that changes results/:   python tools/report_numbers.py
"""
import csv
import json
import math
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
OUT = REPO / "report"
MODEL_KEYS = {"baseline_logreg_pixels": "base", "svm_rbf_dip_features": "svm", "cnn_reference": "cnn"}
SPLIT_KEYS = {"val": "val", "train_sub20k": "trainsub"}


def fmt_pct(v) -> str:
    return f"{100 * float(v):.2f}"


def dec(v, n=3) -> str:
    return f"{float(v):.{n}f}"


# The paper's own numbers (Bird & Lotfi, IEEE Access 2024, Table 2 and Tables 4-6: the
# 2 x Conv128 network without hidden dense layers). They are not a result file of ours,
# so they are typed exactly once, here, and every use in the report goes through \RN.
PAPER_CNN = {"acc": 92.98, "prec": 94.8, "rec": 90.9, "f1": 92.8}


def signed(v) -> str:
    return f"{float(v):+.2f}"


def read(name):
    path = RESULTS / name
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def collect():
    nums = []          # (key, value, source)
    add = lambda k, v, src: nums.append((k, v, src))

    for r in read("val_results.csv"):
        m, s = MODEL_KEYS.get(r["model"], r["model"]), SPLIT_KEYS.get(r["split"], r["split"])
        src = f"val_results.csv ({r['model']}, {r['split']})"
        for col, key in [("accuracy", "acc"), ("precision", "prec"), ("recall", "rec"), ("f1", "f1")]:
            add(f"{s}@{m}@{key}", fmt_pct(r[col]), src)
        add(f"{s}@{m}@auc", dec(r["roc_auc"]), src)
        for c in ("tn", "fp", "fn", "tp", "n"):
            add(f"{s}@{m}@{c}", f"{int(float(r[c])):,}".replace(",", "{,}"), src)

    grid = read("svm_grid.csv")
    if grid:
        accs = [float(r["val_accuracy"]) for r in grid]
        add("grid@svm@accmin", fmt_pct(min(accs)), "svm_grid.csv (min val_accuracy)")
        add("grid@svm@accmax", fmt_pct(max(accs)), "svm_grid.csv (max val_accuracy)")
        add("grid@svm@n", str(len(grid)), "svm_grid.csv (rows)")
    bgrid = read("baseline_grid.csv")
    if bgrid:
        accs = [float(r["val_accuracy"]) for r in bgrid]
        add("grid@base@accmin", fmt_pct(min(accs)), "baseline_grid.csv (min val_accuracy)")
        add("grid@base@accmax", fmt_pct(max(accs)), "baseline_grid.csv (max val_accuracy)")

    man = RESULTS / "stage5a_models.json"
    if man.exists():
        info = json.loads(man.read_text())
        add("svm@C", f"{float(info['svm']['C']):g}", "stage5a_models.json")
        add("svm@gamma", f"{float(info['svm']['gamma']):g}", "stage5a_models.json")
        add("base@C", f"{float(info['baseline']['C']):g}", "stage5a_models.json")
        add("trainsub@size", f"{int(info['train_subsample']['n']):,}".replace(",", "{,}"), "stage5a_models.json")

    for r in read("feature_ablation.csv"):
        g = r["group"].replace("_only", "")
        add(f"abl@{g}@acc", fmt_pct(r["val_accuracy"]), f"feature_ablation.csv ({r['group']})")
        add(f"abl@{g}@auc", dec(r["val_roc_auc"]), f"feature_ablation.csv ({r['group']})")
        add(f"abl@{g}@nfeat", str(r["n_features"]), f"feature_ablation.csv ({r['group']})")

    for r in read("val_robustness.csv"):
        m = MODEL_KEYS.get(r["model"], r["model"])
        src = f"val_robustness.csv ({r['model']}, {r['attack']})"
        pre = f"rob@{m}@{r['attack']}"
        add(f"{pre}@acc", fmt_pct(r["accuracy"]), src)
        add(f"{pre}@prec", fmt_pct(r["precision"]), src)
        add(f"{pre}@rec", fmt_pct(r["recall"]), src)
        add(f"{pre}@auc", dec(r["roc_auc"]), src)
        add(f"{pre}@drop", f"{100 * float(r['acc_drop_vs_clean']):.2f}", src)
        for col in ("psnr_db", "psnr_luma_db"):
            v = r[col]
            add(f"rob@{r['attack']}@{col.replace('_db', '').replace('_', '')}",
                r"$\infty$" if v == "inf" else f"{float(v):.1f}", src)

    for r in read("frequency_stats.csv"):
        add(f"freq@{r['signal']}@d@{r['ring_k']}", f"{float(r['cohens_d']):+.2f}", f"frequency_stats.csv ({r['signal']}, ring {r['ring_k']})")
    res = [float(r["cohens_d"]) for r in read("frequency_stats.csv") if r["signal"] == "residual" and r["ring_k"] != "0"]
    if res:
        add("freq@residual@dmin", f"{min(res):+.2f}", "frequency_stats.csv (residual, rings 1-15, min d)")
        add("freq@residual@dmax", f"{max(res):+.2f}", "frequency_stats.csv (residual, rings 1-15, max d)")

    collect_stage1(add)
    collect_stage5b_7_66(add)
    collect_stage8a(add)
    collect_stage8b(add)
    collect_bonus(add)
    collect_stage10a(add)

    # de-duplicate (PSNR is the same for every model): keep the first
    seen, out = set(), []
    for k, v, s in nums:
        if k not in seen:
            seen.add(k)
            out.append((k, v, s))
    return out


def collect_stage5b_7_66(add):
    """P2-5 (Habiba): numbers from Stage 5B (CNN, 3 seeds), Stage 7 (Grad-CAM) and
    Stage 6.6 (CNN robustness per seed). Std = sample standard deviation (n-1), the same
    convention as the cnn_std row of cnn_val.csv."""
    src_p = "Bird & Lotfi 2024, Tables 2, 4-6 (constant in tools/report_numbers.py)"
    for k, v in PAPER_CNN.items():
        add(f"paper@cnn@{k}", f"{v:.2f}" if k == "acc" else f"{v:.1f}", src_p)

    rows = {r["model"]: r for r in read("cnn_val.csv")}
    for name, r in rows.items():
        tag = {"cnn_mean": "mean", "cnn_std": "std"}.get(name, name.replace("cnn_seed", "s"))
        src = f"cnn_val.csv ({name})"
        for col, key in [("accuracy", "acc"), ("precision", "prec"), ("recall", "rec"), ("f1", "f1")]:
            add(f"cnnval@{tag}@{key}", fmt_pct(r[col]), src)
        add(f"cnnval@{tag}@auc", dec(r["roc_auc"], 4 if tag == "std" else 3), src)
        if r.get("best_epoch"):
            add(f"cnnval@{tag}@bestepoch", str(int(float(r["best_epoch"]))), src)
            add(f"cnnval@{tag}@epochs", str(int(float(r["epochs_run"]))), src)
    if "cnn_mean" in rows:
        add("cnnval@gap", signed(100 * float(rows["cnn_mean"]["accuracy"]) - PAPER_CNN["acc"]),
            "cnn_val.csv (cnn_mean accuracy) minus paper 92.98")

    man = RESULTS / "cnn_models.json"
    if man.exists():
        info = json.loads(man.read_text())
        st = info["settings"]
        add("cnn@params", f"{int(info['parameters']):,}".replace(",", "{,}"), "cnn_models.json")
        add("cnn@refseed", str(info["reference_seed"]), "cnn_models.json")
        add("cnn@batch", str(st["batch_size"]), "cnn_models.json")
        add("cnn@lr", f"{float(st['adam']['lr']):g}", "cnn_models.json")
        add("cnn@eps", f"\\ensuremath{{10^{{{round(math.log10(float(st['adam']['eps'])))}}}}}", "cnn_models.json")
        add("cnn@patience", str(st["patience"]), "cnn_models.json")
        add("cnn@maxepochs", str(st["max_epochs"]), "cnn_models.json")
        add("cnn@nseeds", str(len(info["seeds"])), "cnn_models.json")

    for r in read("gradcam_stats.csv"):
        g = r["group"].replace("_", "")
        src = f"gradcam_stats.csv ({r['group']})"
        add(f"gc@{g}@n", f"{int(r['n']):,}".replace(",", "{,}"), src)
        add(f"gc@{g}@pfake", dec(r["mean_p_fake"]), src)
        add(f"gc@{g}@centre", dec(r["centre_share_true_class"]), src)
        add(f"gc@{g}@centrepred", dec(r["centre_share_predicted_class"]), src)
        add(f"gc@{g}@empty", str(int(r["empty_maps"])), src)

    seed_rows = read("val_robustness_cnn_seeds.csv")
    by_attack = {}
    for r in seed_rows:
        s = r["model"].replace("cnn_seed", "s")
        src = f"val_robustness_cnn_seeds.csv ({r['model']}, {r['attack']})"
        add(f"robseed@{s}@{r['attack']}@acc", fmt_pct(r["accuracy"]), src)
        add(f"robseed@{s}@{r['attack']}@drop", f"{100 * float(r['acc_drop_vs_clean']):.2f}", src)
        by_attack.setdefault(r["attack"], []).append(r)
    for attack, rs in by_attack.items():
        if len(rs) < 2:
            continue
        src = f"val_robustness_cnn_seeds.csv ({attack}, mean/std over {len(rs)} seeds)"
        for col, key in [("accuracy", "acc"), ("acc_drop_vs_clean", "drop")]:
            vals = [100 * float(r[col]) for r in rs]
            add(f"robseed@mean@{attack}@{key}", f"{statistics.mean(vals):.2f}", src)
            add(f"robseed@std@{attack}@{key}", f"{statistics.stdev(vals):.2f}", src)

    # Pre-registered rule (HYPOTHESIS.md): SVM drop vs the CNN's MEAN drop over its seeds.
    svm = [r for r in read("val_robustness.csv")
           if r["model"] == "svm_rbf_dip_features" and r["attack"] == "jpeg_q50"]
    cnn = by_attack.get("jpeg_q50", [])
    if svm and len(cnn) >= 2:
        svm_drop = 100 * float(svm[0]["acc_drop_vs_clean"])
        cnn_mean = statistics.mean(100 * float(r["acc_drop_vs_clean"]) for r in cnn)
        add("hyp@val@q50@margin", signed(svm_drop - cnn_mean),
            "val_robustness.csv (SVM jpeg_q50 drop) minus mean CNN seed drop (val_robustness_cnn_seeds.csv)")


def collect_stage1(add):
    """Stage 1 data check: file counts per split/class and the JPEG format check of a sample."""
    fmt = lambda v: f"{int(v):,}".replace(",", "{,}")
    for r in read("data_stats.csv"):
        add(f"data@{r['split']}@{r['class'].lower()}@n", fmt(r["n_files"]), f"data_stats.csv ({r['split']}, {r['class']})")
    rows = read("format_check.csv")
    if rows:
        src = f"format_check.csv ({len(rows)} sampled training files)"
        add("fmt@n", str(len(rows)), src)
        add("fmt@q75", str(sum(r["jpeg_quality"] == "75" and r["quality_exact"] == "True" for r in rows)), src + ", quality 75 exact")
        add("fmt@sub420", str(sum(r["subsampling"] == "4:2:0" for r in rows)), src + ", 4:2:0")
        add("fmt@size32", str(sum(r["size"] == "32x32" for r in rows)), src + ", 32x32")
        for lab, name in (("0", "real"), ("1", "fake")):
            b = [int(r["bytes"]) for r in rows if r["label"] == lab]
            add(f"fmt@bytes@{name}", f"{statistics.mean(b):.0f}", src + f", mean file size label {lab}")


TEST_MODEL_KEYS = {"baseline_logreg_pixels": "base", "svm_rbf_dip_features": "svm", "cnn_mean": "cnn",
                   "cnn_std": "cnnstd", "cnn_reference": "cnnref",
                   "cnn_seed0": "s0", "cnn_seed1": "s1", "cnn_seed2": "s2"}


def collect_stage8a(add):
    """P3-7: the single official test run (Stage 8A). Read-only: test_results.csv,
    test_robustness.csv and tables.md (the bootstrap interval is only recorded there).
    test@cnn@... = mean over the 3 seeds, test@cnnstd@... = their sample std."""
    for r in read("test_results.csv"):
        m = TEST_MODEL_KEYS.get(r["model"])
        if m is None:
            continue
        src = f"test_results.csv ({r['model']})"
        for col, key in [("accuracy", "acc"), ("precision", "prec"), ("recall", "rec"), ("f1", "f1")]:
            add(f"test@{m}@{key}", fmt_pct(r[col]), src)
        add(f"test@{m}@auc", dec(r["roc_auc"], 4 if m == "cnnstd" else 3), src)
        for c in ("tn", "fp", "fn", "tp"):
            if r.get(c):
                add(f"test@{m}@{c}", f"{int(float(r[c])):,}".replace(",", "{,}"), src)
    rows = {r["model"]: r for r in read("test_results.csv")}
    if "cnn_mean" in rows:
        add("test@cnn@gap", signed(100 * float(rows["cnn_mean"]["accuracy"]) - PAPER_CNN["acc"]),
            "test_results.csv (cnn_mean accuracy) minus paper 92.98")
    val = {r["model"]: r for r in read("cnn_val.csv")}
    if "cnn_mean" in rows and "cnn_mean" in val:
        add("test@cnn@minusval", signed(100 * (float(rows["cnn_mean"]["accuracy"]) - float(val["cnn_mean"]["accuracy"]))),
            "test_results.csv minus cnn_val.csv (cnn_mean accuracy)")
    vr = {r["model"]: r for r in read("val_results.csv") if r["split"] == "val"}
    for name, m in (("baseline_logreg_pixels", "base"), ("svm_rbf_dip_features", "svm")):
        if name in rows and name in vr:
            add(f"test@{m}@minusval", signed(100 * (float(rows[name]["accuracy"]) - float(vr[name]["accuracy"]))),
                f"test_results.csv minus val_results.csv ({name})")

    drops = {}
    for r in read("test_robustness.csv"):
        m = TEST_MODEL_KEYS.get(r["model"])
        if m is None:
            continue
        src = f"test_robustness.csv ({r['model']}, {r['attack']})"
        pre = f"test@rob@{m}@{r['attack']}"
        add(f"{pre}@acc", fmt_pct(r["accuracy"]), src)
        add(f"{pre}@prec", fmt_pct(r["precision"]), src)
        add(f"{pre}@rec", fmt_pct(r["recall"]), src)
        add(f"{pre}@auc", dec(r["roc_auc"]), src)
        add(f"{pre}@drop", f"{100 * float(r['acc_drop_vs_clean']):.2f}", src)
        for col in ("psnr_luma_db",):
            v = r[col]
            add(f"test@rob@{r['attack']}@psnrluma", r"$\infty$" if v == "inf" else f"{float(v):.1f}", src)
        if r["attack"] == "jpeg_q50":
            drops[r["model"]] = 100 * float(r["acc_drop_vs_clean"])

    # Research question (HYPOTHESIS.md): which model is more accurate at each JPEG quality?
    acc = {(r["model"], r["attack"]): 100 * float(r["accuracy"]) for r in read("test_robustness.csv")}
    q = ["clean", "jpeg_q100", "jpeg_q95", "jpeg_q90", "jpeg_q75", "jpeg_q50"]
    gaps = {a: acc[("cnn_mean", a)] - acc[("svm_rbf_dip_features", a)] for a in q
            if ("cnn_mean", a) in acc and ("svm_rbf_dip_features", a) in acc}
    if gaps:
        src = "test_robustness.csv (cnn_mean minus svm accuracy)"
        for a, g in gaps.items():
            add(f"test@cnnminussvm@{a}", f"{g:.2f}", src)
        add("test@cnnminussvm@min", f"{min(gaps.values()):.2f}", src + ", min over clean and Q100-Q50")
        add("test@cnnminussvm@max", f"{max(gaps.values()):.2f}", src + ", max over clean and Q100-Q50")

    # Pre-registered rule on test: SVM drop vs MEAN of the 3 CNN seed drops (exact, not
    # from rounded accuracies; tables.md Table 4 subtracts rounded accuracies -> 5.66 / 0.60).
    seeds = [drops[k] for k in ("cnn_seed0", "cnn_seed1", "cnn_seed2") if k in drops]
    if "svm_rbf_dip_features" in drops and len(seeds) == 3:
        svm = drops["svm_rbf_dip_features"]
        mean = statistics.mean(seeds)
        src = "test_robustness.csv (jpeg_q50 acc_drop_vs_clean; CNN = mean of 3 seeds)"
        add("hyp@test@svmdrop", f"{svm:.2f}", src)
        add("hyp@test@cnnmean", f"{mean:.2f}", src)
        add("hyp@test@cnnstd", f"{statistics.stdev(seeds):.2f}", src)
        add("hyp@test@margin", signed(svm - mean), src)
        add("hyp@test@nseedsabove", str(sum(d > svm for d in seeds)), src + " - seeds whose drop exceeds the SVM's")
        add("hyp@test@verdict", "supported" if svm > mean else "falsified", src + " - rule of HYPOTHESIS.md")
    tables = RESULTS / "tables.md"
    if tables.exists():
        import re
        m = re.search(r"margin of \[([+-][0-9.]+), ([+-][0-9.]+)\] points; ([0-9.]+)% of resamples",
                      tables.read_text(encoding="utf-8"))
        if m:
            src = "tables.md (Stage 8A, Table 4 supplementary paired bootstrap, 2000 resamples, seed 42)"
            add("hyp@test@cilo", m.group(1), src)
            add("hyp@test@cihi", m.group(2), src)
            add("hyp@test@ple0", m.group(3), src)


def collect_stage8b(add):
    """P3-7: Stage 8B failure analysis (clean test errors of the reference models)."""
    mk = {"baseline_logreg_pixels": "base", "svm_rbf_dip_features": "svm", "cnn_reference": "cnn"}
    for r in read("degraded_errors.csv"):
        m = mk.get(r["model"])
        src = f"degraded_errors.csv ({r['model']}, {r['attack']})"
        fmt = lambda v: f"{int(float(v)):,}".replace(",", "{,}")
        pre = f"err@{m}@{r['attack']}"
        add(f"{pre}@n", fmt(r["errors"]), src)
        add(f"{pre}@f2r", fmt(r["fake_called_real"]), src)
        add(f"{pre}@r2f", fmt(r["real_called_fake"]), src)
        add(f"{pre}@new", fmt(r["new_errors_vs_clean"]), src)

    groups = read("error_groups.csv")
    if groups:
        # expected share for the texture flag is 25% by construction (top/bottom quartile of the
        # training class); colour 10% (two 5% tails) - the same constants as src/analysis/failures.py
        expected = {"texture": 0.25, "colour": 0.10}
        by = {}
        for r in groups:
            by.setdefault((mk[r["model"]], r["error_type"]), []).append(r)
        for (m, et), rs in by.items():
            t = {"fake_called_real": "f2r", "real_called_fake": "r2f"}[et]
            src = f"error_groups.csv ({m}, {et}, n={len(rs)})"
            for flag in ("fools_all", "texture", "colour"):
                share = statistics.mean(int(r[f"flag_{flag}"]) for r in rs)
                add(f"err@{m}@{t}@{flag}@share", f"{100 * share:.1f}", src)
                if flag in expected:
                    add(f"err@{m}@{t}@{flag}@enrich", f"{share / expected[flag]:.1f}", src)
        fools = {r["idx"] for r in groups if r["flag_fools_all"] == "1"}
        add("err@foolsall@n", str(len(fools)), "error_groups.csv (distinct images with flag_fools_all)")
        add("err@foolsall@pct", f"{100 * len(fools) / 20000:.1f}", "error_groups.csv (fools_all / 20,000 test images)")

    for r in read("error_by_category.csv"):
        m = mk.get(r["model"])
        add(f"cat@{m}@{r['category']}@{r['class'].lower()}", f"{100 * float(r['error_rate']):.1f}",
            f"error_by_category.csv ({r['model']}, {r['category']}, {r['class']})")
    base_all = [100 * float(r["error_rate"]) for r in read("error_by_category.csv")
                if r["model"] == "baseline_logreg_pixels" and r["class"] == "all"]
    if base_all:
        add("cat@base@min", f"{min(base_all):.0f}", "error_by_category.csv (baseline, all, min)")
        add("cat@base@max", f"{max(base_all):.0f}", "error_by_category.csv (baseline, all, max)")


def collect_bonus(add):
    """P3-7: bonus experiments B4 / B5 (validation only) and B3 (external data). None of
    them uses the CIFAKE test set."""
    for r in read("bonus_b4/b4_summary.csv"):
        src = f"bonus_b4/b4_summary.csv ({r['family']}, {r['variant']}, {r['attack']})"
        pre = f"b4@{r['family']}@{r['variant']}@{r['attack']}"
        add(f"{pre}@acc", fmt_pct(r["accuracy_mean"]), src)
        add(f"{pre}@accstd", fmt_pct(r["accuracy_std"]), src)
        add(f"{pre}@drop", fmt_pct(r["drop_mean"]), src)
        add(f"{pre}@dropstd", fmt_pct(r["drop_std"]), src)
    b4 = {(r["family"], r["variant"], r["attack"]): r for r in read("bonus_b4/b4_summary.csv")}
    for fam in ("cnn", "svm"):
        k1, k2 = (fam, "core", "jpeg_q50"), (fam, "b4", "jpeg_q50")
        if k1 in b4 and k2 in b4:
            add(f"b4@{fam}@q50gain", f"{100 * (float(b4[k2]['accuracy_mean']) - float(b4[k1]['accuracy_mean'])):+.2f}",
                "bonus_b4/b4_summary.csv (b4 minus core, jpeg_q50 accuracy)")
            c1, c2 = (fam, "core", "clean"), (fam, "b4", "clean")
            add(f"b4@{fam}@cleancost", f"{100 * (float(b4[c2]['accuracy_mean']) - float(b4[c1]['accuracy_mean'])):+.2f}",
                "bonus_b4/b4_summary.csv (b4 minus core, clean accuracy)")
    gains = [100 * (float(b4[("cnn", "b4", a)]["accuracy_mean"]) - float(b4[("cnn", "core", a)]["accuracy_mean"]))
             for a in ("resize_x0.75", "resize_x0.5", "blur_s0.5", "blur_s1.0") if ("cnn", "b4", a) in b4]
    if gains:
        add("b4@cnn@lowpassmin", f"{min(gains):+.1f}", "bonus_b4/b4_summary.csv (cnn b4-core, resize/blur, min)")
        add("b4@cnn@lowpassmax", f"{max(gains):+.1f}", "bonus_b4/b4_summary.csv (cnn b4-core, resize/blur, max)")

    b5 = {(r["variant"], r["attack"]): r for r in read("bonus_b5/b5_summary.csv")}
    for (v, a), r in b5.items():
        src = f"bonus_b5/b5_summary.csv ({v}, {a})"
        pre = f"b5@{v}@{a}"
        add(f"{pre}@acc", fmt_pct(r["accuracy_mean"]), src)
        add(f"{pre}@accstd", fmt_pct(r["accuracy_std"]), src)
        add(f"{pre}@drop", fmt_pct(r["drop_mean"]), src)
        add(f"{pre}@dropstd", fmt_pct(r["drop_std"]), src)
        add(f"{pre}@auc", dec(r["auc_mean"]), src)
    diffs = [100 * (float(b5[("hybrid", a)]["accuracy_mean"]) - float(b5[("core", a)]["accuracy_mean"]))
             for a in ("resize_x0.75", "resize_x0.5", "blur_s0.5", "blur_s1.0") if ("hybrid", a) in b5]
    if diffs:
        add("b5@lowpasslossmin", f"{-max(diffs):.1f}", "bonus_b5/b5_summary.csv (core-hybrid accuracy, resize/blur, smallest loss)")
        add("b5@lowpasslossmax", f"{-min(diffs):.1f}", "bonus_b5/b5_summary.csv (core-hybrid accuracy, resize/blur, largest loss)")
    if ("hybrid", "clean") in b5:
        add("b5@cleandiff", f"{100 * (float(b5[('hybrid', 'clean')]['accuracy_mean']) - float(b5[('core', 'clean')]['accuracy_mean'])):+.2f}",
            "bonus_b5/b5_summary.csv (hybrid minus core, clean)")

    mk = {"baseline_logreg_pixels": "base", "svm_rbf_dip_features": "svm", "cnn_mean": "cnn", "cnn_std": "cnnstd"}
    for r in read("bonus_b3/b3_results.csv"):
        m = mk.get(r["model"])
        if m is None:
            continue
        src = f"bonus_b3/b3_results.csv ({r['model']}, {r['generator']})"
        add(f"b3@{m}@{r['generator']}@acc", f"{100 * float(r['accuracy']):.1f}", src)
        if r["auc_vs_real"] != "nan":
            add(f"b3@{m}@{r['generator']}@auc", dec(r["auc_vs_real"], 2), src)
    top = {}
    for r in read("bonus_b3/b3_frequency.csv"):
        if int(r["ring_k"]) in (13, 14, 15):
            top.setdefault(r["generator"], []).append(float(r["cohens_d"]))
            top.setdefault("cifake", {})
            top["cifake"][r["ring_k"]] = float(r["cifake_train_d"])
    for g, ds in top.items():
        vals = list(ds.values()) if isinstance(ds, dict) else ds
        add(f"b3@topd@{g}", f"{statistics.mean(vals):+.2f}", "bonus_b3/b3_frequency.csv (mean Cohen's d, rings 13-15)")


def collect_stage10a(add):
    """P3-7: Stage 10A clean-clone reproduction (results/reproduction_10a.md and the archived
    regenerated files in results/repro_10a/)."""
    rep = RESULTS / "reproduction_10a.md"
    if rep.exists():
        import re
        text = rep.read_text(encoding="utf-8")
        m = re.search(r"\*\*Verdict: ([A-Z ]+)\*\* — (.*)\.", text)
        if m:
            add("repro@verdict", m.group(1).strip().lower(), "reproduction_10a.md (verdict line)")
            for n, status in re.findall(r"(\d+) ([A-Z]+)", m.group(2)):
                add(f"repro@{status.lower()}", n, "reproduction_10a.md (verdict line)")
    seeds = [r for r in read("repro_10a/cnn_val.csv") if r["model"].startswith("cnn_seed")]
    if len(seeds) >= 2:
        accs = [100 * float(r["accuracy"]) for r in seeds]
        src = "repro_10a/cnn_val.csv (10A rerun, 3 seeds)"
        add("repro@cnn@mean", f"{statistics.mean(accs):.2f}", src)
        add("repro@cnn@std", f"{statistics.stdev(accs):.2f}", src)
        for r, a in zip(seeds, accs):
            add(f"repro@cnn@{r['model'].replace('cnn_seed', 's')}", f"{a:.2f}", src)
    rr = [r for r in read("repro_10a/val_robustness_cnn_seeds.csv") if r["attack"] == "jpeg_q50"]
    sv = [r for r in read("repro_10a/val_robustness.csv")
          if r["model"] == "svm_rbf_dip_features" and r["attack"] == "jpeg_q50"]
    if len(rr) >= 2 and sv:
        d = [100 * float(r["acc_drop_vs_clean"]) for r in rr]
        src = "repro_10a/val_robustness_cnn_seeds.csv + val_robustness.csv (jpeg_q50)"
        add("repro@cnn@q50drop", f"{statistics.mean(d):.2f}", src)
        add("repro@cnn@q50dropstd", f"{statistics.stdev(d):.2f}", src)
        add("repro@svm@q50drop", f"{100 * float(sv[0]['acc_drop_vs_clean']):.2f}", src)
    vr = {r["model"]: r for r in read("repro_10a/val_results.csv") if r["split"] == "val"}
    if "baseline_logreg_pixels" in vr:
        add("repro@base@acc", fmt_pct(vr["baseline_logreg_pixels"]["accuracy"]), "repro_10a/val_results.csv (baseline)")
        add("repro@svm@acc", fmt_pct(vr["svm_rbf_dip_features"]["accuracy"]), "repro_10a/val_results.csv (svm)")


def main():
    nums = collect()
    OUT.mkdir(exist_ok=True)
    lines = ["% GENERATED by tools/report_numbers.py from results/ - do not edit by hand.",
             r"\makeatletter",
             r"\providecommand{\RN}[1]{\ifcsname rn@#1\endcsname\csname rn@#1\endcsname"
             r"\else\textcolor{red}{\textbf{??}}\fi}"]
    for k, v, _ in nums:
        lines.append(rf"\expandafter\def\csname rn@{k}\endcsname{{{v}}}")
    lines.append(r"\makeatother")
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    md = ["# Numbers used in the report (generated)", "", "| key | value | source |", "|---|---|---|"]
    md += [f"| `{k}` | {v.replace('{,}', ',')} | {s} |" for k, v, s in nums]
    (OUT / "numbers_list.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {len(nums)} numbers to report/numbers.tex and report/numbers_list.md")


if __name__ == "__main__":
    main()
