"""Bonus B4: JPEG-augmented training (VALIDATION-ONLY experiment).

Question: does training on JPEG-compressed copies make the detectors more robust to JPEG
compression? (Stage 6 / 8A showed that both detectors lose accuracy at JPEG Q50.)

What changes compared with the frozen Core models - and NOTHING else:
  CNN  every training image is re-encoded as JPEG at a random quality 50..100 (a new quality per
       image AND per epoch, so the network sees many compressed versions). The qualities depend only
       on (seed, epoch); the shuffle order, the network, the optimiser, the batch size, the early
       stopping on (clean) validation loss and the 3 seeds are exactly those of Stage 5B
       (src/train.py). So the only difference between a Core seed and a B4 seed is the augmentation.
  SVM  the same 20k training subsample as Stage 5A; each image re-encoded ONCE at a random quality
       50..100 (fixed seed), the 23 features recomputed from the compressed pixels, and the frozen
       Stage 5A hyper-parameters (C=100, gamma=0.01, probability=True) refitted. (The SVM learns
       from a fixed feature table, so a "new quality every epoch" does not exist for it.)
  JPEG code = src/attacks.jpeg (Pillow, 4:2:0), the same function as the Stage 6 attack.

Evaluation: the Stage 6 runner (run_robustness) on the 10,000 VALIDATION images, all 12 conditions
(clean, JPEG 100/95/90/75/50, resize, blur, noise), for 8 detectors: the frozen Core SVM and Core
CNN seeds 0-2, and the B4 SVM and B4 CNN seeds 0-2. The other attacks show side effects (does JPEG
training make blur/resize worse?). Sanity check: every Core row must equal the row already stored in
results/val_robustness.csv / val_robustness_cnn_seeds.csv (same images, same attacks, same models).

RULES (guide, Part 4):
  - never loads or evaluates the CIFAKE TEST set (load_split_images refuses "test"; split="val")
  - new models only: Drive weights/bonus_b4/ ; results only: results/bonus_b4/ (refuses other folders)
  - never overwrites Core weights or any 8A file, never writes test_results.csv / test_robustness.csv /
    tables.md
  - B4 numbers are validation numbers and are reported only in a section labelled
    "Bonus B4 - validation-only experiment"

Writes:
  Drive weights/bonus_b4/  cnn_jpegaug_seed{0,1,2}.pt, svm_jpegaug.joblib, SHA256SUMS.txt, checkpoints/
  results/bonus_b4/  b4_models.json        settings, files + SHA-256, per-seed best epoch
                     b4_cnn_history.csv    per seed and epoch: train loss/acc (on JPEG copies), val loss/acc
                     b4_val_robustness.csv 8 models x 12 conditions (shared metrics)
                     b4_summary.csv / .md  Core vs B4 per family (CNN = mean +/- std of 3 seeds)
                     fig_b4_jpeg_curve.png THE B4 plot: accuracy vs JPEG quality, Core and B4 on the same axes

Run from the repo root on a T4 GPU runtime (~30-40 min; re-run the same line to resume after a disconnect):
    python -m src.bonus.b4_jpeg_aug
    python -m src.bonus.b4_jpeg_aug --smoke      # ~3 min on a small subset, writes to /tmp/b4_smoke only
"""
import argparse
import csv
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.attacks import all_attacks, jpeg
from src.eval.metrics import write_rows
from src.eval.robustness import SEED_FILE, run_robustness
from src.models.classical import images_to_features, make_svm, SVMDetector
from src.models.cnn import (BATCH_SIZE, KERAS_ADAM, CNNDetector, CifakeCNN, default_device, load_cnn,
                            load_cnn_detector, save_cnn, to_input)
from src.models.common import (load_model, save_model, sha256_of, stratified_subsample,
                               update_sha256sums)
from src.models.train import MANIFEST, WEIGHTS_DIR, load_detectors
from src.seeds import set_seed
from src.train import MAX_EPOCHS, PATIENCE, RESULTS, SEEDS, epoch_order, evaluate, load_split_images

B4_DIR = "bonus_b4"
B4_WEIGHTS = WEIGHTS_DIR / B4_DIR
B4_RESULTS = RESULTS / B4_DIR
Q_MIN, Q_MAX = 50, 100                 # random JPEG quality range (both ends included), guide
CNN_AUG_TAG = 4                        # mixed into the quality generator so it differs from other seeds
SVM_AUG_SEED = 4044                    # fixed: the one quality per image of the SVM subsample
JPEG_LEVELS = ("100", "95", "90", "75", "50")
B4_CNN_FILE = "cnn_jpegaug_seed{}.pt"
B4_SVM_FILE = "svm_jpegaug.joblib"
CORE_SVM, B4_SVM = "svm_rbf_dip_features", "svm_jpegaug"
B4_TITLE = "Bonus B4 — validation-only experiment"
CAPTION = ("Bonus B4 — validation-only experiment. Accuracy on the validation images (never the test set) "
           "after JPEG re-encoding. Solid = frozen Core models, dashed = retrained with random JPEG quality 50–100. "
           "CNN = mean of 3 seeds (bars = ±1 std).")


# ---------------- safety: B4 writes only into its own folders ----------------

def check_b4_dir(path: Path) -> Path:
    """Refuse any output folder that is not a bonus_b4 folder (Core weights / results stay untouched)."""
    path = Path(path)
    if path.name != B4_DIR:
        raise PermissionError(f"B4 writes only into a '{B4_DIR}' folder, not {path}")
    return path


# ---------------- the augmentation ----------------

def random_jpeg(images: np.ndarray, qualities) -> np.ndarray:
    """Re-encode image i at JPEG quality qualities[i] (the Stage 6 attack code, one call per quality)."""
    qualities = np.asarray(qualities)
    if qualities.shape != (len(images),):
        raise ValueError("one quality per image")
    if len(qualities) and (qualities.min() < 1 or qualities.max() > 100):
        raise ValueError("JPEG quality must be in 1..100")
    out = np.empty_like(images)
    for q in np.unique(qualities):
        rows = np.flatnonzero(qualities == q)
        out[rows] = jpeg(images[rows], int(q))
    return out


def epoch_qualities(n: int, seed: int, epoch: int) -> np.ndarray:
    """Random JPEG quality per training image for one (seed, epoch): a function of those two numbers
    only, so a resumed run sees exactly the same compressed images as an uninterrupted one."""
    rng = np.random.default_rng([CNN_AUG_TAG, seed, epoch])
    return rng.integers(Q_MIN, Q_MAX + 1, size=n)


def augmented_copy(X: np.ndarray, seed: int, epoch: int) -> np.ndarray:
    return random_jpeg(X, epoch_qualities(len(X), seed, epoch))


# ---------------- CNN: Stage 5B training loop + per-epoch JPEG copies ----------------

def train_aug_seed(seed: int, X_tr, y_tr, X_va, y_va, weights_dir: Path, max_epochs: int = MAX_EPOCHS,
                   patience: int = PATIENCE, batch_size: int = BATCH_SIZE, device=None, log=None) -> dict:
    """Same loop as src/train.py train_one_seed (same init seed, shuffle order, optimiser, early stopping
    on CLEAN validation loss, resumable checkpoint); the only change is that every epoch trains on a
    fresh JPEG-compressed copy of the training images. The next epoch's copy is prepared on the CPU in
    a background thread while the GPU trains the current epoch."""
    device = torch.device(device) if device is not None else default_device()
    log = log or (lambda msg: print(msg, flush=True))
    weights_dir = check_b4_dir(weights_dir)
    best_path = weights_dir / B4_CNN_FILE.format(seed)
    ckpt_path = weights_dir / "checkpoints" / f"cnn_jpegaug_seed{seed}_last.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    if torch.cuda.is_available():
        torch.use_deterministic_algorithms(True, warn_only=True)
    model = CifakeCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), **KERAS_ADAM)
    loss_fn = nn.BCEWithLogitsLoss()
    state = {"epoch": 0, "best_val_loss": math.inf, "best_epoch": 0, "bad_epochs": 0,
             "stopped_early": False, "history": []}
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state = ck["state"]
        log(f"  B4 seed {seed}: resuming after epoch {state['epoch']} (best epoch {state['best_epoch']})")

    ytr = torch.from_numpy(np.asarray(y_tr, dtype=np.int64)).to(device)
    Xva, yva = torch.from_numpy(X_va).to(device), torch.from_numpy(np.asarray(y_va, dtype=np.int64)).to(device)
    n = len(X_tr)
    first = state["epoch"] + 1
    with ThreadPoolExecutor(max_workers=1) as pool:
        nxt = pool.submit(augmented_copy, X_tr, seed, first) if first <= max_epochs and not state["stopped_early"] else None
        for epoch in range(first, max_epochs + 1):
            if state["stopped_early"]:
                break
            t0 = time.time()
            Xtr = torch.from_numpy(nxt.result()).to(device)          # this epoch's JPEG copies
            nxt = pool.submit(augmented_copy, X_tr, seed, epoch + 1) if epoch < max_epochs else None
            model.train()
            order = epoch_order(n, seed, epoch).to(device)            # same order as the Core seed
            run_loss, run_correct = 0.0, 0
            for i in range(0, n, batch_size):
                idx = order[i:i + batch_size]
                z = model(to_input(Xtr[idx]))
                loss = loss_fn(z, ytr[idx].float())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                run_loss += loss.item() * len(idx)
                run_correct += ((z.detach() >= 0).long() == ytr[idx]).sum().item()
            val_loss, val_acc = evaluate(model, Xva, yva)              # CLEAN validation images
            improved = val_loss < state["best_val_loss"]
            if improved:
                state.update(best_val_loss=val_loss, best_epoch=epoch, bad_epochs=0)
                save_cnn(model, best_path, seed=seed, epoch=epoch, val_loss=val_loss, val_accuracy=val_acc,
                         augmentation=f"random JPEG quality {Q_MIN}-{Q_MAX} per image and epoch")
            else:
                state["bad_epochs"] += 1
                state["stopped_early"] = state["bad_epochs"] >= patience
            state["epoch"] = epoch
            state["history"].append({"seed": seed, "epoch": epoch, "train_loss": run_loss / n,
                                     "train_accuracy": run_correct / n, "val_loss": val_loss,
                                     "val_accuracy": val_acc, "seconds": round(time.time() - t0, 1)})
            tmp = ckpt_path.with_suffix(".pt.tmp")
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer": opt.state_dict(), "state": state}, tmp)
            tmp.replace(ckpt_path)
            log(f"  B4 seed {seed} epoch {epoch:2d}: train loss {run_loss / n:.4f} acc {run_correct / n:.4f} "
                f"(JPEG copies) | val loss {val_loss:.4f} acc {val_acc:.4f}{'  *best*' if improved else ''}  "
                f"({time.time() - t0:.0f} s)")
            if state["stopped_early"] and nxt is not None:
                nxt.cancel()
    reason = "early stopping" if state["stopped_early"] else f"max epochs ({max_epochs})"
    log(f"  B4 seed {seed}: done after {state['epoch']} epochs ({reason}); best epoch {state['best_epoch']}")
    return {"seed": seed, "epochs_run": state["epoch"], "best_epoch": state["best_epoch"],
            "best_val_loss": state["best_val_loss"], "history": state["history"], "file": best_path.name}


# ---------------- SVM: same subsample, one random JPEG copy, frozen hyper-parameters ----------------

def svm_training_set(X_sub: np.ndarray, seed: int = SVM_AUG_SEED):
    """One JPEG copy per subsample image (quality fixed by `seed`) -> (pixels, qualities)."""
    q = np.random.default_rng(seed).integers(Q_MIN, Q_MAX + 1, size=len(X_sub))
    return random_jpeg(X_sub, q), q


def train_aug_svm(X_sub, y_sub, C: float, gamma: float):
    Xa, q = svm_training_set(X_sub)
    t0 = time.time()
    F = images_to_features(Xa)
    print(f"  B4 SVM: features of {len(Xa)} JPEG copies ({time.time() - t0:.0f} s); "
          f"quality mean {q.mean():.1f}, range {q.min()}-{q.max()}", flush=True)
    t0 = time.time()
    pipe = make_svm(C, gamma, probability=True).fit(F, y_sub)
    print(f"  B4 SVM: fitted C={C}, gamma={gamma}, probability=True ({time.time() - t0:.0f} s)", flush=True)
    return pipe


class FeatureMemo:
    """The Core SVM and the B4 SVM use the same 23 features; the runner gives both detectors the SAME
    degraded array object, so the features are computed once per attack instead of twice."""

    def __init__(self):
        self.images, self.features = None, None

    def __call__(self, images: np.ndarray) -> np.ndarray:
        if images is not self.images:
            self.images, self.features = images, images_to_features(images)
        return self.features


class MemoSVMDetector(SVMDetector):
    def __init__(self, pipeline, name: str, memo: FeatureMemo):
        super().__init__(pipeline, name)
        self.memo = memo

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(self.memo(images))[:, 1]


# ---------------- comparison: sanity check, summary, THE plot ----------------

def core_sanity(rows, stored_rows) -> int:
    """Every Core row (model, attack) must have the accuracy already stored by Stage 6 / 6.6. Returns
    the number of rows compared; a mismatch is a bug (different images, attack code or model)."""
    stored = {(r["model"], r["attack"]): float(r["accuracy"]) for r in stored_rows}
    n = 0
    for r in rows:
        key = (r["model"], r["attack"])
        if key in stored:
            if abs(round(r["accuracy"], 4) - stored[key]) > 1e-9:
                raise AssertionError(f"Core row {key}: {r['accuracy']:.4f} here vs {stored[key]:.4f} stored")
            n += 1
    return n


def family_of(model: str):
    """model name -> (family, variant); family in {cnn, svm}, variant in {core, b4}."""
    if model == CORE_SVM:
        return "svm", "core"
    if model == B4_SVM:
        return "svm", "b4"
    if model.startswith("cnn_jpegaug_seed"):
        return "cnn", "b4"
    if model.startswith("cnn_seed"):
        return "cnn", "core"
    raise ValueError(model)


def summarise_b4(rows):
    """One row per (family, variant, attack): accuracy mean / std over the models of that group
    (CNN: 3 seeds; SVM: 1 model, std 0) + the accuracy drop vs clean (mean / std over seeds)."""
    groups = {}
    for r in rows:
        fam, var = family_of(r["model"])
        groups.setdefault((fam, var, r["attack"]), []).append(r)
    out = []
    for (fam, var, attack), rs in groups.items():
        acc = np.array([r["accuracy"] for r in rs])
        drop = np.array([r["acc_drop_vs_clean"] for r in rs])
        sd = (lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
        out.append({"family": fam, "variant": var, "attack": attack, "group_family": rs[0]["family"],
                    "level": rs[0]["level"], "n_models": len(rs), "accuracy_mean": float(acc.mean()),
                    "accuracy_std": sd(acc), "drop_mean": float(drop.mean()), "drop_std": sd(drop)})
    return out


def summary_markdown(summary, n_val: int = 10000) -> str:
    get = {(s["family"], s["variant"], s["attack"]): s for s in summary}
    attacks = [a.name for a in all_attacks()]
    head = "| attack | " + " | ".join(f"{f.upper()} {v}" for f in ("cnn", "svm") for v in ("core", "b4")) + " |"
    lines = [f"## {B4_TITLE}", "",
             f"Accuracy (%) on the {n_val:,} VALIDATION images (never the test set). CNN = mean ± std of 3 seeds.",
             "core = frozen Core model; b4 = retrained with random JPEG quality 50-100.", "",
             head, "|" + "---|" * 5]
    for a in attacks:
        cells = []
        for f in ("cnn", "svm"):
            for v in ("core", "b4"):
                s = get.get((f, v, a))
                cells.append("-" if s is None else f"{100 * s['accuracy_mean']:.2f}" +
                             (f" ± {100 * s['accuracy_std']:.2f}" if s["n_models"] > 1 else ""))
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    lines += ["", "Clean -> JPEG Q50 accuracy drop (points):", ""]
    for f in ("cnn", "svm"):
        c, b = get.get((f, "core", "jpeg_q50")), get.get((f, "b4", "jpeg_q50"))
        if c and b:
            lines.append(f"- {f.upper()}: Core {100 * c['drop_mean']:.2f} -> B4 {100 * b['drop_mean']:.2f}"
                         + (f" (std {100 * c['drop_std']:.2f} / {100 * b['drop_std']:.2f}, 3 seeds)" if c["n_models"] > 1 else ""))
    return "\n".join(lines) + "\n"


def plot_b4(summary, out: Path, n_val: int) -> None:
    """THE B4 figure: accuracy vs JPEG quality, Core (solid) and B4 (dashed) on the same axes."""
    xs_names = ["clean"] + [f"jpeg_q{q}" for q in JPEG_LEVELS]
    xs = np.arange(len(xs_names))
    get = {(s["family"], s["variant"], s["attack"]): s for s in summary}
    style = {"cnn": ("#00b894", "^", "CNN"), "svm": ("#257de0", "o", "SVM (DIP features)")}
    fig, ax = plt.subplots(figsize=(9, 6))
    for fam in ("cnn", "svm"):
        colour, marker, label = style[fam]
        for var, ls, face, name in (("core", "-", colour, "Core (frozen)"), ("b4", "--", "white", "B4 JPEG-augmented")):
            ss = [get.get((fam, var, a)) for a in xs_names]
            if any(s is None for s in ss):
                continue
            y = np.array([100 * s["accuracy_mean"] for s in ss])
            e = np.array([100 * s["accuracy_std"] for s in ss])
            ax.errorbar(xs, y, yerr=e if fam == "cnn" else None, color=colour, linestyle=ls, linewidth=2,
                        marker=marker, markersize=9, markerfacecolor=face, markeredgewidth=2, capsize=4,
                        label=f"{label} — {name}")
            ax.annotate(f"{y[-1]:.1f}%", (xs[-1], y[-1]), textcoords="offset points", xytext=(10, 0),
                        va="center", fontsize=11, color="#191919")
    ax.set_xticks(xs, ["clean\n(orig. Q75)"] + [f"Q{q}" for q in JPEG_LEVELS])
    ax.set_xlim(-0.3, len(xs) - 0.4)
    ax.set_xlabel("JPEG quality (lower = stronger compression)")
    ax.set_ylabel("validation accuracy (%)")
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=11)
    ax.set_title(f"{B4_TITLE}\nAccuracy vs JPEG quality (validation, n = {n_val:,})", fontsize=14)
    fig.text(0.01, 0.01, CAPTION, fontsize=9, color="#444444", wrap=True, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------- the B4 run ----------------

def main(seeds=SEEDS, weights_dir: Path = B4_WEIGHTS, results_dir: Path = B4_RESULTS,
         core_weights: Path = WEIGHTS_DIR, core_results: Path = RESULTS, max_epochs: int = MAX_EPOCHS,
         patience: int = PATIENCE, subset=None, svm_n=None):
    """subset=(n_train, n_val) and svm_n only for the smoke run (never with the real folders)."""
    weights_dir, results_dir = check_b4_dir(weights_dir), check_b4_dir(results_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    device = default_device()
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print("loading train + val images (never test) ...", flush=True)
    X_tr, y_tr = load_split_images("train")
    X_va, y_va = load_split_images("val")
    info5a = json.loads((Path(core_results) / MANIFEST).read_text())
    sub = stratified_subsample(y_tr)                       # the Stage 5A 20k subsample (indices into train)
    if subset is not None:                                 # smoke run only
        rng = np.random.default_rng(0)
        tr = np.sort(rng.choice(len(y_tr), subset[0], replace=False))
        va = np.sort(rng.choice(len(y_va), subset[1], replace=False))
        sub = tr[np.sort(rng.choice(len(tr), svm_n or 1000, replace=False))]
        X_tr, y_tr, X_va, y_va = X_tr[tr], y_tr[tr], X_va[va], y_va[va]
        sub = np.searchsorted(tr, sub)
    print(f"train {len(y_tr)}, val {len(y_va)}, SVM subsample {len(sub)}")

    # ---- B4 CNN: 3 seeds (resumable) ----
    summaries = [train_aug_seed(s, X_tr, y_tr, X_va, y_va, weights_dir, max_epochs, patience, device=device)
                 for s in seeds]
    hashes = {sm["file"]: sha256_of(weights_dir / sm["file"]) for sm in summaries}
    write_rows(results_dir / "b4_cnn_history.csv", [h for sm in summaries for h in sm["history"]], replace_all=True)

    # ---- B4 SVM (trained once; a re-run reuses the saved file) ----
    C, gamma = info5a["svm"]["C"], info5a["svm"]["gamma"]
    svm_path = weights_dir / B4_SVM_FILE
    if svm_path.exists():
        pipe = load_model(svm_path)
        print(f"  B4 SVM: reusing {svm_path.name}")
    else:
        pipe = train_aug_svm(X_tr[sub], y_tr[sub], C, gamma)
        save_model(pipe, svm_path)
    hashes[B4_SVM_FILE] = sha256_of(svm_path)
    update_sha256sums(weights_dir, hashes)

    # ---- the Stage 6 runner on VALIDATION: 4 Core + 4 B4 detectors, all 12 conditions ----
    memo = FeatureMemo()
    _, core_svm = load_detectors(core_weights, core_results)
    detectors = [MemoSVMDetector(core_svm.pipeline, CORE_SVM, memo), MemoSVMDetector(pipe, B4_SVM, memo)]
    detectors += [load_cnn_detector(core_weights, core_results, seed=s, device=device) for s in seeds]
    detectors += [CNNDetector(load_cnn(weights_dir / B4_CNN_FILE.format(s), hashes[B4_CNN_FILE.format(s)], device),
                              f"cnn_jpegaug_seed{s}", device) for s in seeds]
    print(f"\nrobustness on VALIDATION ({len(y_va)} images): {[d.name for d in detectors]}", flush=True)
    rows = run_robustness(detectors, X_va, y_va, split="val")
    write_rows(results_dir / "b4_val_robustness.csv", rows, replace_all=True)

    if subset is None:                                     # Core rows must match Stage 6 / 6.6 exactly
        stored = []
        for name in ("val_robustness.csv", SEED_FILE):
            with open(Path(core_results) / name, newline="") as f:
                stored += list(csv.DictReader(f))
        n = core_sanity(rows, stored)
        print(f"sanity: {n} Core rows identical to the stored Stage 6 / 6.6 rows -> OK")
    else:
        print("sanity vs stored Core rows skipped (smoke subset)")

    summary = summarise_b4(rows)
    write_rows(results_dir / "b4_summary.csv", summary, replace_all=True)
    md = summary_markdown(summary, len(y_va))
    (results_dir / "b4_summary.md").write_text(md)
    plot_b4(summary, results_dir / "fig_b4_jpeg_curve.png", len(y_va))
    manifest = {"experiment": B4_TITLE, "split": "val", "n_val": len(y_va), "test_set_used": False,
                "augmentation": {"quality_range": [Q_MIN, Q_MAX], "jpeg": "src/attacks.jpeg (Pillow, 4:2:0)",
                                 "cnn": "new random quality per image and epoch, generator seed [4, seed, epoch]",
                                 "svm": f"one random quality per subsample image, seed {SVM_AUG_SEED}"},
                "cnn": {"settings": "identical to Stage 5B (src/train.py)", "max_epochs": max_epochs, "patience": patience,
                        "seeds": {str(sm["seed"]): {"file": sm["file"], "sha256": hashes[sm["file"]],
                                                    "best_epoch": sm["best_epoch"], "epochs_run": sm["epochs_run"],
                                                    "best_val_loss": sm["best_val_loss"]} for sm in summaries}},
                "svm": {"file": B4_SVM_FILE, "sha256": hashes[B4_SVM_FILE], "C": C, "gamma": gamma, "probability": True,
                        "train_subsample": len(sub)},
                "subset": list(subset) if subset else None}
    (results_dir / "b4_models.json").write_text(json.dumps(manifest, indent=1))
    print("\n" + md)
    print("wrote", results_dir, "and", weights_dir)
    return rows, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bonus B4: JPEG-augmented training, validation only.")
    ap.add_argument("--smoke", action="store_true", help="2,000 train / 1,000 val, 2 epochs, /tmp/b4_smoke only")
    a = ap.parse_args()
    if a.smoke:
        main(weights_dir=Path("/tmp/b4_smoke/weights") / B4_DIR, results_dir=Path("/tmp/b4_smoke/results") / B4_DIR,
             max_epochs=2, subset=(2000, 1000), svm_n=1000)
    else:
        main()
