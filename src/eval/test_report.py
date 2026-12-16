"""Stage 8A.3-8A.4: test figures and results/tables.md, built ONLY from the saved CSV files.

No model runs here and no image is opened: every number in tables.md and in the figures is read
from test_robustness.csv / test_results.csv / test_predictions.csv.gz (written by
src/eval/test_run.py) and, for the validation columns, from the Stage 5-6 CSVs. So the tables can
be rebuilt at any time (8B, 10A, report) without touching the test set:
    python -m src.eval.test_report

The hypothesis verdict follows HYPOTHESIS.md exactly: the prediction ("the SVM loses accuracy
faster under JPEG") is FALSIFIED if the SVM's clean -> JPEG Q50 accuracy drop is smaller than or
equal to the CNN's drop, CNN = mean over its 3 seeds. Added for interpretation (not part of the
pre-registered rule, and labelled so): a paired bootstrap over test images of
    difference = SVM drop - CNN mean drop
which says how much of the margin could be sampling noise of the 20,000 test images. It does not
include seed-to-seed variation, which is shown separately (the 3 seeds' drops).
"""
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parents[2] / "results"
PAPER_CNN_ACC = 0.9298          # Bird & Lotfi, Table 2 (docs/paper_settings.md)
D9_TOLERANCE = 0.03             # D9: within 3 points of 92.98% = reproduced
BOOT_N = 2000
BOOT_SEED = 42
MODELS = ["baseline_logreg_pixels", "svm_rbf_dip_features", "cnn_mean"]
LABEL = {"baseline_logreg_pixels": "Baseline (pixels)", "svm_rbf_dip_features": "SVM (DIP features)",
         "cnn_mean": "CNN (mean ± std, 3 seeds)", "cnn_reference": "CNN reference seed"}
# same colour per model as the validation figures (src/eval/robustness.py); marker = second cue
STYLE = {"svm_rbf_dip_features": ("#257de0", "o"), "baseline_logreg_pixels": ("#f47230", "s"),
         "cnn_mean": ("#00b894", "^")}
FAMILIES = [("jpeg", "fig_jpeg_curve_test.png", "JPEG quality (lower = stronger compression)", "JPEG compression"),
            ("resize", "fig_robustness_resize_test.png", "resize factor (down, then back to 32x32)", "resizing"),
            ("blur", "fig_robustness_blur_test.png", "Gaussian blur sigma (pixels)", "Gaussian blur"),
            ("noise", "fig_robustness_noise_test.png", "Gaussian noise sigma (grey levels)", "Gaussian noise")]
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13})


def read_csv(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pct(v, nd=2) -> str:
    return f"{100 * float(v):.{nd}f}"


# ---------------------------------------------------------------- figures

def plot_family(rows, family: str, out: Path, xlabel: str, title: str) -> None:
    split = rows[0]["split"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    std = {r["attack"]: float(r["accuracy"]) for r in rows if r["model"] == "cnn_std"}
    ends = []
    for model in MODELS:
        mine = [r for r in rows if r["model"] == model and r["family"] in ("clean", family)]
        xs = ["clean\n(orig. Q75)" if r["family"] == "clean" else r["level"] for r in mine]
        ys = np.array([100 * float(r["accuracy"]) for r in mine])
        colour, marker = STYLE[model]
        ax.plot(xs, ys, color=colour, marker=marker, markersize=8, linewidth=2, label=LABEL[model])
        if model == "cnn_mean":
            err = np.array([100 * std[r["attack"]] for r in mine])
            ax.fill_between(range(len(xs)), ys - err, ys + err, color=colour, alpha=0.18, linewidth=0)
        ends.append((ys[-1], len(xs) - 1))
    placed = []                                   # end labels, nudged apart so close values do not overlap
    for y, x in sorted(ends):
        ty = max(y, placed[-1] + 3.5) if placed else y
        placed.append(ty)
        ax.annotate(f"{y:.1f}%", (x, y), xytext=(x + 0.12, ty), textcoords="data", va="center",
                    fontsize=11, color="#191919")
    ax.axhline(50, color="#999999", linestyle="--", linewidth=1)
    ax.text(0.02, 51, "chance (50%)", color="#666666", fontsize=10, transform=ax.get_yaxis_transform())
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"{'test' if split == 'test' else 'validation'} accuracy (%)")
    lowest = min(100 * float(r["accuracy"]) for r in rows if r["model"] in MODELS and r["family"] in ("clean", family))
    ax.set_ylim(min(40, 5 * np.floor(lowest / 5) - 5), 100)
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=11)
    ax.set_title(f"Accuracy under {title} ({split}, n = {int(rows[0]['n']):,})", pad=36)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- hypothesis

def q50_drops(rows):
    acc = {(r["model"], r["attack"]): float(r["accuracy"]) for r in rows}
    svm = acc[("svm_rbf_dip_features", "clean")] - acc[("svm_rbf_dip_features", "jpeg_q50")]
    seeds = sorted({r["model"] for r in rows if r["model"].startswith("cnn_seed")})
    cnn = {s: acc[(s, "clean")] - acc[(s, "jpeg_q50")] for s in seeds}
    return svm, cnn


def verdict(svm_drop: float, cnn_drops: dict) -> str:
    """HYPOTHESIS.md rule: falsified if SVM drop <= CNN drop (mean over 3 seeds)."""
    return "supported" if svm_drop > float(np.mean(list(cnn_drops.values()))) else "falsified"


def bootstrap_margin(pred_path: Path, n_boot: int = BOOT_N, seed: int = BOOT_SEED, chunk: int = 100):
    """Paired bootstrap over images of (SVM drop - CNN mean drop) at JPEG Q50. The same resampled
    images are used for every model and both conditions, so the pairing is kept. Returns (lo, hi)
    of the 95% percentile interval and the share of resamples with margin <= 0."""
    need = {}
    with gzip.open(pred_path, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["attack"] in ("clean", "jpeg_q50") and (r["model"] == "svm_rbf_dip_features" or r["model"].startswith("cnn_seed")):
                need.setdefault((r["model"], r["attack"]), []).append((int(r["idx"]), int(r["label"]), float(r["p_fake"])))
    correct = {}
    for k, v in need.items():
        v.sort()
        lab, p = np.array([x[1] for x in v]), np.array([x[2] for x in v])
        correct[k] = ((p >= 0.5).astype(int) == lab).astype(np.float64)
    seeds = sorted({m for m, _ in correct if m.startswith("cnn_seed")})
    svm_d = correct[("svm_rbf_dip_features", "clean")] - correct[("svm_rbf_dip_features", "jpeg_q50")]
    cnn_d = np.mean([correct[(s, "clean")] - correct[(s, "jpeg_q50")] for s in seeds], axis=0)
    diff = svm_d - cnn_d                                     # per-image contribution to the margin
    n = len(diff)
    rng = np.random.default_rng(seed)
    stats = []
    for start in range(0, n_boot, chunk):
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=min(chunk, n_boot - start))
        stats.append(counts @ diff / n)
    stats = np.concatenate(stats)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)), float(np.mean(stats <= 0)), float(diff.mean())


# ---------------------------------------------------------------- tables.md

def build_report(results_dir: Path = RESULTS, val_dir: Path = RESULTS, log=print) -> None:
    results_dir, val_dir = Path(results_dir), Path(val_dir)
    rob = read_csv(results_dir / "test_robustness.csv")
    split = rob[0]["split"]
    info = json.loads((results_dir / "test_run.json").read_text())
    for fam, fname, xl, title in FAMILIES:
        plot_family(rob, fam, results_dir / fname, xl, title)

    acc = {(r["model"], r["attack"]): r for r in rob}
    attacks = list(dict.fromkeys(r["attack"] for r in rob))
    seeds = sorted({r["model"] for r in rob if r["model"].startswith("cnn_seed")})
    val = {r["model"]: r for r in read_csv(val_dir / "val_results.csv") if r["split"] == "val"}
    val.update({r["model"]: r for r in read_csv(val_dir / "cnn_val.csv")})
    S = "Test" if split == "test" else "Validation (SMOKE TEST - not test results)"
    L = [f"# Stage 8A tables — {S}", "",
         f"Built by `src/eval/test_report.py` from `test_results.csv`, `test_robustness.csv` and "
         f"`test_predictions.csv.gz`; nothing is typed by hand. Run: commit `{info['commit'][:12]}`, "
         f"{info['started_utc']}, {info['device']}, n = {info['n_images']:,} ({info['n_real']:,} REAL / "
         f"{info['n_fake']:,} FAKE). Accuracy in %, positive class = FAKE.", ""]

    # Table 1: clean
    L += ["## Table 1 — Clean images", "",
          "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Validation acc. | Test − val. |",
          "|---|---|---|---|---|---|---|---|"]
    for m in ["baseline_logreg_pixels", "svm_rbf_dip_features", *seeds, "cnn_mean", "cnn_reference"]:
        r = acc[(m, "clean")]
        name = {"cnn_mean": "**CNN mean ± std (3 seeds)**"}.get(m, LABEL.get(m, f"CNN {m.replace('cnn_', '')}"))
        if m == "cnn_mean":
            sd = acc[("cnn_std", "clean")]
            cells = [f"{pct(r[c])} ± {pct(sd[c])}" for c in ("accuracy", "precision", "recall", "f1", "roc_auc")]
        else:
            cells = [pct(r[c]) for c in ("accuracy", "precision", "recall", "f1", "roc_auc")]
        v = val.get(m)
        cells += [pct(v["accuracy"]), f"{100 * (float(r['accuracy']) - float(v['accuracy'])):+.2f}"] if v else ["—", "—"]
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    cm, cs = float(acc[("cnn_mean", "clean")]["accuracy"]), float(acc[("cnn_std", "clean")]["accuracy"])
    rep = abs(cm - PAPER_CNN_ACC) <= D9_TOLERANCE
    L += ["", f"**D9 reproduction check:** CNN {split} accuracy {pct(cm)} ± {pct(cs)}% (mean ± std of 3 seeds) vs the paper's "
          f"{pct(PAPER_CNN_ACC)}% -> difference {100 * (cm - PAPER_CNN_ACC):+.2f} points -> "
          f"**{'reproduced' if rep else 'NOT reproduced'}** (tolerance ± {100 * D9_TOLERANCE:.0f} points).", ""]

    # Table 2: accuracy under every attack
    L += ["## Table 2 — Accuracy under each degradation", "",
          "| Attack | PSNR luma (dB) | Baseline | SVM | CNN mean ± std | CNN reference | Most accurate |",
          "|---|---|---|---|---|---|---|"]
    for a in attacks:
        b, s, c, sd, ref = (acc[(m, a)] for m in ("baseline_logreg_pixels", "svm_rbf_dip_features", "cnn_mean", "cnn_std", "cnn_reference"))
        best = max(("baseline_logreg_pixels", "svm_rbf_dip_features", "cnn_mean"), key=lambda m: float(acc[(m, a)]["accuracy"]))
        L.append(f"| {a} | {('%.2f' % float(b['psnr_luma_db'])) if a != 'clean' else '—'} | {pct(b['accuracy'])} | {pct(s['accuracy'])} | "
                 f"{pct(c['accuracy'])} ± {pct(sd['accuracy'])} | {pct(ref['accuracy'])} | {LABEL[best].split(' (')[0]} |")
    L += ["", "## Table 3 — Accuracy drop vs clean (points; positive = worse)", "",
          "| Attack | Baseline | SVM | CNN mean ± std | " + " | ".join(f"CNN {s.replace('cnn_', '')}" for s in seeds) + " |",
          "|---|---|---|---|" + "---|" * len(seeds)]
    for a in attacks[1:]:
        d = lambda m: f"{100 * float(acc[(m, a)]['acc_drop_vs_clean']):.2f}"
        L.append(f"| {a} | {d('baseline_logreg_pixels')} | {d('svm_rbf_dip_features')} | {d('cnn_mean')} ± {d('cnn_std')} | "
                 + " | ".join(d(s) for s in seeds) + " |")

    # Table 4: hypothesis
    svm_d, cnn_d = q50_drops(rob)
    cnn_mean_d, cnn_sd_d = float(np.mean(list(cnn_d.values()))), float(np.std(list(cnn_d.values()), ddof=1))
    v = verdict(svm_d, cnn_d)
    lo, hi, p_le0, _ = bootstrap_margin(results_dir / "test_predictions.csv.gz")
    L += ["", "## Table 4 — Pre-registered hypothesis (HYPOTHESIS.md)", "",
          "Rule: the prediction \"the SVM loses accuracy faster than the CNN under JPEG\" is **falsified** if the SVM's "
          "clean -> Q50 accuracy drop is smaller than or equal to the CNN's drop (CNN = mean over its 3 seeds).", "",
          "| Quantity | Value (points) |", "|---|---|",
          f"| SVM drop, clean -> Q50 | {100 * svm_d:.2f} |"]
    L += [f"| CNN {s.replace('cnn_', '')} drop | {100 * d:.2f} |" for s, d in cnn_d.items()]
    L += [f"| CNN mean ± std drop | {100 * cnn_mean_d:.2f} ± {100 * cnn_sd_d:.2f} |",
          f"| Margin = SVM drop − CNN mean drop | {100 * (svm_d - cnn_mean_d):+.2f} |", "",
          f"**Verdict ({split}, pre-registered rule): prediction {v.upper()}.**", "",
          f"Supplementary (not part of the rule): paired bootstrap over the {info['n_images']:,} images "
          f"({BOOT_N} resamples, seed {BOOT_SEED}) gives a 95% interval for the margin of "
          f"[{100 * lo:+.2f}, {100 * hi:+.2f}] points; {100 * p_le0:.1f}% of resamples have margin <= 0. "
          f"The interval covers image sampling only; the seed-to-seed spread of the CNN drop is the ± above. "
          f"Number of seeds whose drop exceeds the SVM's: {sum(d >= svm_d for d in cnn_d.values())} of {len(cnn_d)}."]
    vr = val_dir / "val_robustness.csv"
    vs = val_dir / "val_robustness_cnn_seeds.csv"
    if split == "test" and vr.exists() and vs.exists():
        v_svm, _ = q50_drops([r for r in read_csv(vr) if r["model"] == "svm_rbf_dip_features"] + read_csv(vs))
        _, v_cnn = q50_drops(read_csv(vr) + read_csv(vs))
        L += ["", f"Validation preview (Stage 6.6) for comparison: SVM drop {100 * v_svm:.2f} vs CNN mean "
              f"{100 * np.mean(list(v_cnn.values())):.2f} ± {100 * np.std(list(v_cnn.values()), ddof=1):.2f} points -> "
              f"{verdict(v_svm, v_cnn)} (weak evidence, as recorded)."]

    # which model is more accurate at each JPEG quality (the research question's "stays more accurate")
    jp = [a for a in attacks if a == "clean" or a.startswith("jpeg_")]
    L += ["", "## Table 5 — Research question: is the SVM more accurate than the CNN at each JPEG quality?", "",
          "| Quality | SVM | CNN mean | SVM − CNN (points) |", "|---|---|---|---|"]
    for a in jp:
        s, c = float(acc[("svm_rbf_dip_features", a)]["accuracy"]), float(acc[("cnn_mean", a)]["accuracy"])
        L.append(f"| {'clean (Q75 files)' if a == 'clean' else a.replace('jpeg_q', 'Q')} | {pct(s)} | {pct(c)} | {100 * (s - c):+.2f} |")
    L += ["", "Figures: `fig_jpeg_curve_test.png`, `fig_robustness_resize_test.png`, `fig_robustness_blur_test.png`, "
          "`fig_robustness_noise_test.png` (CNN band = ± 1 std over seeds).", ""]
    (results_dir / "tables.md").write_text("\n".join(L))
    log(f"  wrote tables.md and 4 figures; hypothesis on {split}: SVM drop {100 * svm_d:.2f} vs CNN mean "
        f"{100 * cnn_mean_d:.2f} ± {100 * cnn_sd_d:.2f} -> {v}; bootstrap 95% [{100 * lo:+.2f}, {100 * hi:+.2f}]")


if __name__ == "__main__":
    build_report()
