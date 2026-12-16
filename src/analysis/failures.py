"""Stage 8B: failure-case analysis, read ONLY from the saved Stage 8A files.

No model runs here and no test feature is computed: every prediction, spectrum, feature vector,
contribution map and Grad-CAM map comes from the files Stage 8A wrote (their SHA-256 is checked
against results/TEST_SHA256SUMS.txt first). Training data is used only as the reference
("what is typical for a REAL / FAKE image"): the train feature cache and the 20k training images.

Models analysed: baseline, SVM and the reference CNN (seed 0, the one with Grad-CAM maps).

What it writes (results/):
  error_by_category.csv   8B.3 clean error rate per model x CIFAR-10 category (+ Wilson 95% CI)
  degraded_errors.csv     errors under each attack, kept SEPARATE from clean errors (counts only)
  error_groups.csv        8B.2 every clean error of every model with its cause group and the numbers behind it
  errors.md               8B.1-8B.4 tables + the 20 examples per model + draft one-sentence causes
  fig_errors_<model>_<type>.png   10 FAKE->REAL and 10 REAL->FAKE errors per model, each with its
                                  spectrum and a model-appropriate explanation (6 figures)
  fig_baseline_weights.png        the logistic-regression weight map (32x32x3)
  fig_error_by_category.png       clean error rate per category and model
  fig_category_check.png          8B.0 training images per file-name suffix (confirms the category names)

CIFAR-10 CATEGORY: CIFAKE file names end in " (k).jpg" with k = 2..10, or have no suffix; each
suffix occurs 1,000 times per class in test. We read the suffix as the CIFAR-10 class index
(no suffix = 1) in the standard order airplane, automobile, ..., truck. This mapping is an
ASSUMPTION about the dataset, so 8B.0 draws 8 training images per suffix; the names are used only
after a person has checked that figure (recorded in the log).

CAUSE GROUPS (8B.2), defined here BEFORE looking at the test errors; each clean error gets the FIRST
group that applies:
  1. fools_all      all three models are wrong on the image ("very realistic fake" for FAKE,
                    "real that looks generated" for REAL). Expected share if the models erred
                    independently = product of the other two models' error rates for that class.
  2. texture        detail outside the typical range of its own class: a FAKE with LESS high-frequency
                    energy than 75% of training fakes, or a REAL with MORE than 75% of training reals.
                    High-frequency energy = mean of the FFT rings 13-15 (the band where Stage 4 found
                    the largest REAL/FAKE difference). Expected share by chance = 25%.
  3. colour         mean HSV saturation outside the 5-95th percentile of training images of its class
                    (very grey or very saturated). Expected share by chance = 10%.
  4. category       its CIFAR-10 category has a clearly higher error rate for that model and class
                    (Wilson 95% lower bound above the model's overall error rate for that class).
  5. no_clear_cause none of the above.
A group counts as evidence only if its share among errors is clearly above the chance share
(enrichment = observed / expected); the guide: three well-evidenced groups beat six thin ones.

Run from the repo root (CPU, ~1-2 min):
    python -m src.analysis.failures --check-categories     # 8B.0, then look at the figure
    python -m src.analysis.failures                        # 8B.1-8B.4
"""
import csv
import json
import re
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import DATA_ROOT
from src.eval.metrics import write_rows
from src.features.build import FEATURE_NAMES, load_cache
from src.models.common import load_images, sha256_of
from src.models.train import CACHE_DIR, SHARED_DIR
from src.split import REPO, SPLIT_DIR, dataset_base, read_idx

RESULTS = REPO / "results"
DRIVE_8A = SHARED_DIR / "results_8a"
MODELS = ("baseline_logreg_pixels", "svm_rbf_dip_features", "cnn_reference")
SHORT = {"baseline_logreg_pixels": "baseline", "svm_rbf_dip_features": "svm", "cnn_reference": "cnn"}
NICE = {"baseline_logreg_pixels": "Baseline (pixels)", "svm_rbf_dip_features": "SVM (DIP features)",
        "cnn_reference": "CNN (reference seed)"}
MODEL_COLOUR = {"svm_rbf_dip_features": "#257de0", "baseline_logreg_pixels": "#f47230", "cnn_reference": "#00b894"}
CATEGORY_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
HF_RINGS = ("fft_r13", "fft_r14", "fft_r15")
GROUPS = ("fools_all", "texture", "colour", "category", "no_clear_cause")
N_EXAMPLES = 10            # per model and error type -> 20 per model
EXAMPLE_SEED = 42
TEXTURE_Q, COLOUR_Q = 25, 5
plt.rcParams.update({"font.size": 11})


# ---------------------------------------------------------------- inputs

def category_of(relpath: str) -> int:
    """0..9 from the CIFAKE file name: ' (k).ext' -> k-1, no suffix -> 0 (see module docstring)."""
    m = re.search(r" \((\d+)\)\.\w+$", relpath)
    k = int(m.group(1)) if m else 1
    if not 1 <= k <= 10:
        raise ValueError(f"unexpected file-name suffix in {relpath}")
    return k - 1


def verify_8a_files(results_dir: Path, drive_dir: Path) -> None:
    """Every file in TEST_SHA256SUMS.txt must still have its 8A hash (results/ and Drive results_8a/)."""
    for ln in (Path(results_dir) / "TEST_SHA256SUMS.txt").read_text().splitlines():
        if not ln.strip():
            continue
        h, label = ln.split(None, 1)
        folder, name = label.split("/", 1)
        p = (Path(results_dir) if folder == "results" else Path(drive_dir)) / name
        if sha256_of(p) != h:
            raise RuntimeError(f"{label} differs from the Stage 8A hash - do not analyse a changed file")


def load_predictions(results_dir: Path, models=MODELS, ref_seed: int = 0) -> pd.DataFrame:
    """Long table model, attack, idx, label, p_fake, wrong; cnn_reference = the reference seed's rows."""
    df = pd.read_csv(Path(results_dir) / "test_predictions.csv.gz")
    df.loc[df["model"] == f"cnn_seed{ref_seed}", "model"] = "cnn_reference"
    df = df[df["model"].isin(models)].copy()
    df["wrong"] = ((df["p_fake"] >= 0.5).astype(int) != df["label"]).astype(int)
    return df


def wilson(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval of a proportion k/n (better than p +/- 1.96 se for small or extreme p)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def saturation(images: np.ndarray) -> np.ndarray:
    """Mean HSV saturation per image in [0, 1] (0 = grey, 1 = fully saturated colours)."""
    return np.array([cv2.cvtColor(im, cv2.COLOR_RGB2HSV)[..., 1].mean() / 255.0 for im in images])


def hf_energy(features: np.ndarray) -> np.ndarray:
    cols = [FEATURE_NAMES.index(c) for c in HF_RINGS]
    return features[:, cols].mean(axis=1)


def train_reference(cache_dir: Path, results_dir: Path, root) -> dict:
    """Class-wise reference values from TRAINING data only: feature means/stds (90k cache), the
    high-frequency energy percentiles, and saturation percentiles of the fixed 20k training images."""
    X, y, names = load_cache("train", cache_dir)
    assert list(names) == FEATURE_NAMES
    ref = {"mean": X.mean(0), "std": X.std(0), "mean_real": X[y == 0].mean(0), "mean_fake": X[y == 1].mean(0)}
    hf = hf_energy(X)
    ref["hf_q_fake_low"] = float(np.percentile(hf[y == 1], TEXTURE_Q))
    ref["hf_q_real_high"] = float(np.percentile(hf[y == 0], 100 - TEXTURE_Q))
    base = dataset_base(root if root is not None else DATA_ROOT)
    sub = [(base / rel, lab) for rel, lab in (ln.split("\t") for ln in
           (Path(results_dir) / "train_subsample_20k.idx").read_text().splitlines() if ln.strip())]
    sub = [(p, int(l)) for p, l in sub]
    sat = saturation(load_images(sub))
    ys = np.array([l for _, l in sub])
    for c, name in ((0, "real"), (1, "fake")):
        ref[f"sat_lo_{name}"] = float(np.percentile(sat[ys == c], COLOUR_Q))
        ref[f"sat_hi_{name}"] = float(np.percentile(sat[ys == c], 100 - COLOUR_Q))
    return ref


# ---------------------------------------------------------------- 8B.3 categories, degraded counts

def category_table(df: pd.DataFrame, categories: np.ndarray) -> list:
    rows = []
    clean = df[df["attack"] == "clean"]
    for m in MODELS:
        d = clean[clean["model"] == m].sort_values("idx")
        for c in range(10):
            sel = d[categories[d["idx"].to_numpy()] == c]
            for cls, cls_name in ((None, "all"), (0, "REAL"), (1, "FAKE")):
                s = sel if cls is None else sel[sel["label"] == cls]
                k, n = int(s["wrong"].sum()), len(s)
                lo, hi = wilson(k, n)
                rows.append({"model": m, "category": CATEGORY_NAMES[c], "class": cls_name, "n": n, "errors": k,
                             "error_rate": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi})
    return rows


def degraded_table(df: pd.DataFrame) -> list:
    rows = []
    for m in MODELS:
        d = df[df["model"] == m]
        clean = d[d["attack"] == "clean"].set_index("idx")["wrong"]
        for atk, a in d.groupby("attack", sort=False):
            a = a.set_index("idx")
            w = a["wrong"]
            rows.append({"model": m, "attack": atk, "n": len(a), "errors": int(w.sum()),
                         "fake_called_real": int(((a["label"] == 1) & (w == 1)).sum()),
                         "real_called_fake": int(((a["label"] == 0) & (w == 1)).sum()),
                         "new_errors_vs_clean": int(((w == 1) & (clean.loc[a.index] == 0)).sum()),
                         "fixed_vs_clean": int(((w == 0) & (clean.loc[a.index] == 1)).sum())})
    return rows


# ---------------------------------------------------------------- 8B.2 cause groups

def assign_groups(df: pd.DataFrame, ex: dict, categories: np.ndarray, ref: dict, cat_rows: list) -> pd.DataFrame:
    """One row per clean error per model: its numbers, every flag, and the first group that applies."""
    clean = df[df["attack"] == "clean"]
    wrong = {m: clean[clean["model"] == m].sort_values("idx")["wrong"].to_numpy() for m in MODELS}
    p = {m: clean[clean["model"] == m].sort_values("idx")["p_fake"].to_numpy() for m in MODELS}
    labels = clean[clean["model"] == MODELS[0]].sort_values("idx")["label"].to_numpy()
    pos = {int(i): k for k, i in enumerate(ex["idx"])}            # image idx -> row in test_explain.npz
    hf = hf_energy(ex["svm_features"])
    sat = saturation(ex["images"])
    overall = {(m, c): wrong[m][labels == c].mean() for m in MODELS for c in (0, 1)}
    high_cat = {(r["model"], CATEGORY_NAMES.index(r["category"]), 0 if r["class"] == "REAL" else 1)
                for r in cat_rows if r["class"] != "all" and r["ci_low"] > overall[(r["model"], 0 if r["class"] == "REAL" else 1)]}
    rows = []
    for m in MODELS:
        for i in np.flatnonzero(wrong[m]):
            k = pos[int(i)]                                        # every clean error is in the bundle (8A)
            lab = int(labels[i])
            flags = {"fools_all": all(wrong[o][i] for o in MODELS),
                     "texture": (hf[k] < ref["hf_q_fake_low"]) if lab == 1 else (hf[k] > ref["hf_q_real_high"]),
                     "colour": not (ref[f"sat_lo_{'fake' if lab else 'real'}"] <= sat[k] <= ref[f"sat_hi_{'fake' if lab else 'real'}"]),
                     "category": (m, int(categories[i]), lab) in high_cat}
            group = next((g for g in GROUPS[:-1] if flags[g]), "no_clear_cause")
            rows.append({"model": m, "idx": int(i), "label": lab, "error_type": "fake_called_real" if lab else "real_called_fake",
                         "category": CATEGORY_NAMES[categories[i]], "p_fake": float(p[m][i]),
                         "hf_energy": float(hf[k]), "saturation": float(sat[k]),
                         **{f"flag_{g}": int(v) for g, v in flags.items()}, "group": group})
    return pd.DataFrame(rows)


def group_summary(g: pd.DataFrame, df: pd.DataFrame) -> list:
    """Per model and error type: share of errors with each flag vs the share expected by chance."""
    clean = df[df["attack"] == "clean"]
    err_rate = {(m, c): clean[(clean["model"] == m) & (clean["label"] == c)]["wrong"].mean() for m in MODELS for c in (0, 1)}
    out = []
    for m in MODELS:
        for et, lab in (("fake_called_real", 1), ("real_called_fake", 0)):
            s = g[(g["model"] == m) & (g["error_type"] == et)]
            others = [o for o in MODELS if o != m]
            expected = {"fools_all": err_rate[(others[0], lab)] * err_rate[(others[1], lab)],
                        "texture": TEXTURE_Q / 100, "colour": 2 * COLOUR_Q / 100, "category": float("nan")}
            for flag, exp in expected.items():
                share = s[f"flag_{flag}"].mean() if len(s) else float("nan")
                out.append({"model": m, "error_type": et, "n_errors": len(s), "flag": flag, "share": share,
                            "expected_by_chance": exp, "enrichment": share / exp if exp and exp == exp else float("nan"),
                            "assigned_first": int((s["group"] == flag).sum())})
            out.append({"model": m, "error_type": et, "n_errors": len(s), "flag": "no_clear_cause",
                        "share": float((s["group"] == "no_clear_cause").mean()) if len(s) else float("nan"),
                        "expected_by_chance": float("nan"), "enrichment": float("nan"),
                        "assigned_first": int((s["group"] == "no_clear_cause").sum())})
    return out


# ---------------------------------------------------------------- figures

def pick_examples(g: pd.DataFrame, model: str, error_type: str, n: int = N_EXAMPLES, seed: int = EXAMPLE_SEED):
    """n errors of one model and type, drawn at random with a fixed seed (not the most striking ones)."""
    s = g[(g["model"] == model) & (g["error_type"] == error_type)].sort_values("idx")
    rng = np.random.default_rng(seed)
    return s.iloc[np.sort(rng.choice(len(s), size=min(n, len(s)), replace=False))] if len(s) else s


def _show(ax, img, title=None):
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def plot_examples(model, error_type, ex_rows, ex, gc, ref, out: Path) -> None:
    pos = {int(i): k for k, i in enumerate(ex["idx"])}
    gpos = {int(i): k for k, i in enumerate(gc["idx"])}
    n = len(ex_rows)
    ncol = 3 if model == "baseline_logreg_pixels" else 4
    fig, axes = plt.subplots(max(n, 1), ncol, figsize=(2.4 * ncol + 1.2, 2.25 * max(n, 1)), squeeze=False)
    res_glcm = [i for i, f in enumerate(FEATURE_NAMES) if not f.startswith("fft_")]
    for r, (_, e) in enumerate(ex_rows.iterrows()):
        k = pos[e["idx"]]
        img = ex["images"][k]
        _show(axes[r, 0], img, f"#{e['idx']} {e['category']}\nP(fake) {e['p_fake']:.2f} | {e['group']}")
        axes[r, 1].imshow(ex["log_spectrum"][k], cmap="magma", interpolation="nearest")
        axes[r, 1].set_xticks([]); axes[r, 1].set_yticks([])
        if r == 0:
            axes[r, 1].set_title("log spectrum", fontsize=9)
        if model == "cnn_reference":
            j = gpos[e["idx"]]
            for c, key, t in ((2, "cam_predicted", "Grad-CAM: predicted class"), (3, "cam_true", "Grad-CAM: true class")):
                axes[r, c].imshow(img, interpolation="nearest")
                axes[r, c].imshow(gc[key][j].astype(np.float32), cmap="jet", alpha=0.45, vmin=0, vmax=1, interpolation="bilinear")
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                if r == 0:
                    axes[r, c].set_title(t, fontsize=9)
        elif model == "svm_rbf_dip_features":
            f = ex["svm_features"][k]
            a = axes[r, 2]
            a.plot(range(16), ref["mean_real"][:16], "--", color="#6a4ce2", lw=1.5, label="train REAL mean")
            a.plot(range(16), ref["mean_fake"][:16], "--", color="#e0465b", lw=1.5, label="train FAKE mean")
            a.plot(range(16), f[:16], color="#191919", lw=2, label="this image")
            a.set_xticks([0, 5, 10, 15]); a.tick_params(labelsize=7)
            if r == 0:
                a.set_title("radial FFT profile", fontsize=9)
                a.legend(fontsize=6, frameon=False)
            z = (f[res_glcm] - ref["mean"][res_glcm]) / ref["std"][res_glcm]
            zr = (ref["mean_real"][res_glcm] - ref["mean"][res_glcm]) / ref["std"][res_glcm]
            zf = (ref["mean_fake"][res_glcm] - ref["mean"][res_glcm]) / ref["std"][res_glcm]
            b = axes[r, 3]
            yy = np.arange(len(res_glcm))
            b.barh(yy, z, color="#999999", height=0.6)
            b.scatter(zr, yy, marker="|", s=120, color="#6a4ce2", zorder=3)
            b.scatter(zf, yy, marker="|", s=120, color="#e0465b", zorder=3)
            b.axvline(0, color="#cccccc", lw=0.8)
            b.set_yticks(yy); b.set_yticklabels([FEATURE_NAMES[i].replace("glcm_", "").replace("res_", "res ") for i in res_glcm], fontsize=6)
            b.tick_params(axis="x", labelsize=7)
            if r == 0:
                b.set_title("z-scores (| = class means)", fontsize=9)
        else:
            c = ex["baseline_contribution"][k].astype(np.float32).sum(axis=2)
            v = float(np.abs(c).max()) or 1.0
            im = axes[r, 2].imshow(c, cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
            axes[r, 2].set_xticks([]); axes[r, 2].set_yticks([])
            axes[r, 2].set_title(("pixel contribution (red = FAKE)\n" if r == 0 else "") +
                                 f"logit {float(ex['baseline_logit'][k]):+.2f}", fontsize=8)
    kind = "FAKE images called REAL" if error_type == "fake_called_real" else "REAL images called FAKE"
    fig.suptitle(f"{NICE[model]}: {n} {kind} (clean test, random, seed {EXAMPLE_SEED})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_weights(ex, out: Path) -> None:
    w = np.asarray(ex["baseline_weight_map"], dtype=np.float32)
    v = float(np.abs(w).max())
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for c, (a, t) in enumerate(zip(axes, ["R", "G", "B", "sum of R, G, B"])):
        img = w[..., c] if c < 3 else w.sum(axis=2)
        lim = v if c < 3 else float(np.abs(img).max())
        h = a.imshow(img, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        a.set_title(t); a.set_xticks([]); a.set_yticks([])
        fig.colorbar(h, ax=a, fraction=0.046)
    fig.suptitle("Baseline logistic regression: weight per standardised pixel (red = pushes towards FAKE)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_categories(cat_rows, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.27
    x = np.arange(10)
    for j, m in enumerate(MODELS):
        rs = [r for r in cat_rows if r["model"] == m and r["class"] == "all"]
        y = np.array([100 * r["error_rate"] for r in rs])
        lo = y - np.array([100 * r["ci_low"] for r in rs])
        hi = np.array([100 * r["ci_high"] for r in rs]) - y
        ax.bar(x + (j - 1) * width, y, width - 0.03, color=MODEL_COLOUR[m], label=NICE[m],
               yerr=[lo, hi], error_kw={"elinewidth": 1, "ecolor": "#555555"})
    ax.set_xticks(x); ax.set_xticklabels(CATEGORY_NAMES, rotation=30)
    ax.set_ylabel("clean test error rate (%)")
    ax.grid(axis="y", color="#e5e5e5"); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Error rate per CIFAR-10 category (2,000 test images each; bars = Wilson 95% CI)", pad=30)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def category_check(root=None, out: Path = RESULTS / "fig_category_check.png", per: int = 8, split_dir: Path = SPLIT_DIR) -> None:
    """8B.0: 'per' TRAINING images (REAL) for every file-name suffix, labelled with the assumed category.
    A person confirms the names before they are used (log). Training images only."""
    items = [(dataset_base(root if root is not None else DATA_ROOT) / rel, lab) for rel, lab in read_idx("train", split_dir)]
    real = [(p, l) for p, l in items if l == 0]
    fig, axes = plt.subplots(10, per, figsize=(per * 1.2, 13))
    for c in range(10):
        chosen = [it for it in real if category_of(it[0].as_posix()) == c][:per]
        imgs = load_images(chosen, log_every=10 ** 9)
        for j in range(per):
            _show(axes[c, j], imgs[j])
        axes[c, 0].set_ylabel(f"suffix {'none' if c == 0 else f'({c + 1})'}\n= {CATEGORY_NAMES[c]}?", fontsize=9,
                              rotation=0, ha="right", va="center")
    fig.suptitle("8B.0: training REAL images per file-name suffix - do the names fit?", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("wrote", out)


# ---------------------------------------------------------------- errors.md

def fmt_pct(v, nd=1):
    return "—" if v != v else f"{100 * v:.{nd}f}%"


def write_markdown(out: Path, df, g, summary, cat_rows, deg_rows, ablation_csv: Path) -> None:
    clean = df[df["attack"] == "clean"]
    L = ["# Stage 8B — Failure analysis (clean test errors; degraded errors separately)", "",
         "Generated by `src/analysis/failures.py` from the saved Stage 8A files only (hashes checked against "
         "`TEST_SHA256SUMS.txt`); no model was run on the test set. CNN = reference seed 0 (the model with Grad-CAM maps). "
         "Text in [brackets] is the draft interpretation, to be confirmed after looking at the figures.", "",
         f"## 1. How many errors (clean test, n = {clean['idx'].nunique():,})", "",
         "| Model | Errors | FAKE called REAL | REAL called FAKE | Fooled all three models |", "|---|---|---|---|---|"]
    for m in MODELS:
        s = g[g["model"] == m]
        L.append(f"| {NICE[m]} | {len(s):,} | {(s['error_type'] == 'fake_called_real').sum():,} | "
                 f"{(s['error_type'] == 'real_called_fake').sum():,} | {int(s['flag_fools_all'].sum()):,} |")
    n_all = int(g[g["model"] == MODELS[0]]["flag_fools_all"].sum())
    L += ["", f"{n_all:,} images are misclassified by all three models.", "",
          "## 2. Cause groups (8B.2)", "",
          "Rules fixed in the code before looking at the errors (module docstring); each error gets the first group that applies "
          "(fools_all → texture → colour → category → no_clear_cause). *Share* = fraction of that model's errors of that type with the "
          "flag (flags can overlap); *expected* = share if the flag were unrelated to the error; enrichment > 1.5 with many errors = evidence.", "",
          "| Model | Error type | n | Flag | Share | Expected by chance | Enrichment | Assigned to this group |",
          "|---|---|---|---|---|---|---|---|"]
    for r in summary:
        L.append(f"| {SHORT[r['model']]} | {r['error_type']} | {r['n_errors']:,} | {r['flag']} | {fmt_pct(r['share'])} | "
                 f"{fmt_pct(r['expected_by_chance'], 2)} | {'—' if r['enrichment'] != r['enrichment'] else f'{r['enrichment']:.2f}'} | {r['assigned_first']:,} |")
    L += ["", "Draft one-sentence explanations (8B.4) — keep only the groups the table supports:", "",
          "- **fools_all:** [these images carry none of the cues any of the three models use: fakes whose texture, colour and frequency "
          "content are within the range of real photos, and real photos that look generated (e.g. smooth studio-like backgrounds).]",
          "- **texture:** [the detectors rely on high-frequency detail (Stage 4: FAKE has more energy at rings 13-15), so a smooth fake looks "
          "real and a highly textured real photo looks fake; this is the SVM's main weakness because its features are mostly frequency energy.]",
          "- **colour:** [very grey or very saturated images are rare in training, and only the baseline and the CNN see colour (the SVM is grey-level only, D2).]",
          "- **category:** [some CIFAR-10 categories are harder because generated images of that category are closer to the real photos "
          "(or the real photos of it are unusual).]",
          "- **no_clear_cause:** [errors none of our measured properties explain; shown honestly as unexplained.]", "",
          "## 3. Error rate per CIFAR-10 category (8B.3, `error_by_category.csv`, `fig_error_by_category.png`)", "",
          "Category names: from the file-name suffix, checked visually in `fig_category_check.png` (see log).", "",
          "| Category | " + " | ".join(f"{SHORT[m]} all | {SHORT[m]} REAL→FAKE | {SHORT[m]} FAKE→REAL" for m in MODELS) + " |",
          "|---|" + "---|" * (3 * len(MODELS))]
    for c in CATEGORY_NAMES:
        cells = []
        for m in MODELS:
            for cls in ("all", "REAL", "FAKE"):
                r = next(r for r in cat_rows if r["model"] == m and r["category"] == c and r["class"] == cls)
                cells.append(fmt_pct(r["error_rate"]))
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "## 4. Errors under degradation (kept separate; counts only, explanations exist for clean errors only)", "",
          "| Model | Attack | Errors | FAKE→REAL | REAL→FAKE | New vs clean | Fixed vs clean |", "|---|---|---|---|---|---|---|"]
    for r in deg_rows:
        L.append(f"| {SHORT[r['model']]} | {r['attack']} | {r['errors']:,} | {r['fake_called_real']:,} | {r['real_called_fake']:,} | "
                 f"{r['new_errors_vs_clean']:,} | {r['fixed_vs_clean']:,} |")
    L += ["", "## 5. Twenty examples per model (8B.1)", "",
          "Random errors (seed 42, 10 of each type), each with its saved spectrum and an explanation that fits the model:", "",
          "- CNN: Grad-CAM of the predicted and of the true class (`gradcam_test.npz`) — `fig_errors_cnn_*.png`.",
          "- SVM: its radial FFT profile against the training REAL/FAKE mean profiles, and z-scores of its residual and GLCM features "
          "(| = training class means) — `fig_errors_svm_*.png`.",
          "- Baseline: the per-pixel contribution map (`test_explain.npz`) — `fig_errors_baseline_*.png`; the global weight map — "
          "`fig_baseline_weights.png`.", "",
          "SVM feature-group importance (5A.4 ablation, validation):", "", "| Features | Validation accuracy |", "|---|---|"]
    with open(ablation_csv, newline="") as f:
        for r in csv.DictReader(f):
            L.append(f"| {r['group']} | {fmt_pct(float(r['val_accuracy']), 2)} |")
    L += ["", "## 6. Genuine weakness or noisy label?", "",
          "CIFAKE's labels come from the source (CIFAR-10 photo vs Stable Diffusion image), so a label is wrong only if the dataset "
          "itself is wrong. Signs that point to the image rather than the model: all three models (and all CNN seeds) are confidently "
          "wrong; a person looking at it cannot tell either; it is a near-duplicate of an image of the other class. Signs of a model "
          "weakness: only one model fails, the other models are confident and right, and the failure follows a measurable property "
          "(texture, colour, category) that is rare in training. We report the first case as \"fools all models\", not as label noise, "
          "because we cannot check the generation source.", ""]
    Path(out).write_text("\n".join(L))


# ---------------------------------------------------------------- main

def main(results_dir: Path = RESULTS, drive_dir: Path = DRIVE_8A, cache_dir: Path = CACHE_DIR, root=None,
         split_dir: Path = SPLIT_DIR, log=print):
    results_dir = Path(results_dir)
    if not (results_dir / "TEST_RUN.lock").exists():
        raise RuntimeError("Stage 8B needs the finished Stage 8A run (results/TEST_RUN.lock).")
    verify_8a_files(results_dir, drive_dir)
    run = json.loads((results_dir / "test_run.json").read_text())
    ref_seed = int(run["cnn_reference"].replace("cnn_seed", ""))
    rel = [r for r, _ in read_idx("test", split_dir)]               # file NAMES only, no pixels
    categories = np.array([category_of(r) for r in rel])
    df = load_predictions(results_dir, ref_seed=ref_seed)
    ex = dict(np.load(Path(drive_dir) / "test_explain.npz"))
    gc = dict(np.load(Path(drive_dir) / "gradcam_test.npz"))
    log(f"8A files verified; {len(rel):,} test names; bundles: explain {len(ex['idx']):,}, Grad-CAM {len(gc['idx']):,} images")
    ref = train_reference(cache_dir, results_dir, root)
    log(f"training reference: HF energy q25 FAKE {ref['hf_q_fake_low']:.3f}, q75 REAL {ref['hf_q_real_high']:.3f}; "
        f"saturation REAL {ref['sat_lo_real']:.3f}-{ref['sat_hi_real']:.3f}, FAKE {ref['sat_lo_fake']:.3f}-{ref['sat_hi_fake']:.3f}")

    cat_rows = category_table(df, categories)
    write_rows(results_dir / "error_by_category.csv", cat_rows, key=("model", "category", "class"), replace_all=True)
    deg_rows = degraded_table(df)
    write_rows(results_dir / "degraded_errors.csv", deg_rows, key=("model", "attack"), replace_all=True)
    g = assign_groups(df, ex, categories, ref, cat_rows)
    g.to_csv(results_dir / "error_groups.csv", index=False, float_format="%.4f")
    summary = group_summary(g, df)

    for m in MODELS:
        for et in ("fake_called_real", "real_called_fake"):
            plot_examples(m, et, pick_examples(g, m, et), ex, gc, ref, results_dir / f"fig_errors_{SHORT[m]}_{et}.png")
    plot_weights(ex, results_dir / "fig_baseline_weights.png")
    plot_categories(cat_rows, results_dir / "fig_error_by_category.png")
    write_markdown(results_dir / "errors.md", df, g, summary, cat_rows, deg_rows, results_dir / "feature_ablation.csv")

    for m in MODELS:
        s = g[g["model"] == m]
        log(f"{SHORT[m]:8s} clean errors {len(s):5d}  groups: " + "  ".join(f"{k} {v}" for k, v in s["group"].value_counts().reindex(GROUPS, fill_value=0).items()))
    for r in summary:
        if r["flag"] != "no_clear_cause":
            log(f"  {SHORT[r['model']]:8s} {r['error_type']:16s} {r['flag']:9s} share {fmt_pct(r['share'])} "
                f"expected {fmt_pct(r['expected_by_chance'], 2)}")
    log(f"wrote errors.md, error_by_category.csv, degraded_errors.csv, error_groups.csv and 9 figures to {results_dir}")
    return g, summary


if __name__ == "__main__":
    category_check() if "--check-categories" in sys.argv[1:] else main()
