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


def pct(v) -> str:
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
            add(f"{s}@{m}@{key}", pct(r[col]), src)
        add(f"{s}@{m}@auc", dec(r["roc_auc"]), src)
        for c in ("tn", "fp", "fn", "tp", "n"):
            add(f"{s}@{m}@{c}", f"{int(float(r[c])):,}".replace(",", "{,}"), src)

    grid = read("svm_grid.csv")
    if grid:
        accs = [float(r["val_accuracy"]) for r in grid]
        add("grid@svm@accmin", pct(min(accs)), "svm_grid.csv (min val_accuracy)")
        add("grid@svm@accmax", pct(max(accs)), "svm_grid.csv (max val_accuracy)")
        add("grid@svm@n", str(len(grid)), "svm_grid.csv (rows)")
    bgrid = read("baseline_grid.csv")
    if bgrid:
        accs = [float(r["val_accuracy"]) for r in bgrid]
        add("grid@base@accmin", pct(min(accs)), "baseline_grid.csv (min val_accuracy)")
        add("grid@base@accmax", pct(max(accs)), "baseline_grid.csv (max val_accuracy)")

    man = RESULTS / "stage5a_models.json"
    if man.exists():
        info = json.loads(man.read_text())
        add("svm@C", f"{float(info['svm']['C']):g}", "stage5a_models.json")
        add("svm@gamma", f"{float(info['svm']['gamma']):g}", "stage5a_models.json")
        add("base@C", f"{float(info['baseline']['C']):g}", "stage5a_models.json")
        add("trainsub@size", f"{int(info['train_subsample']['n']):,}".replace(",", "{,}"), "stage5a_models.json")

    for r in read("feature_ablation.csv"):
        g = r["group"].replace("_only", "")
        add(f"abl@{g}@acc", pct(r["val_accuracy"]), f"feature_ablation.csv ({r['group']})")
        add(f"abl@{g}@auc", dec(r["val_roc_auc"]), f"feature_ablation.csv ({r['group']})")
        add(f"abl@{g}@nfeat", str(r["n_features"]), f"feature_ablation.csv ({r['group']})")

    for r in read("val_robustness.csv"):
        m = MODEL_KEYS.get(r["model"], r["model"])
        src = f"val_robustness.csv ({r['model']}, {r['attack']})"
        pre = f"rob@{m}@{r['attack']}"
        add(f"{pre}@acc", pct(r["accuracy"]), src)
        add(f"{pre}@prec", pct(r["precision"]), src)
        add(f"{pre}@rec", pct(r["recall"]), src)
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

    collect_stage5b_7_66(add)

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
            add(f"cnnval@{tag}@{key}", pct(r[col]), src)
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
        add(f"robseed@{s}@{r['attack']}@acc", pct(r["accuracy"]), src)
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
