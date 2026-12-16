"""Bonus B5: hybrid CNN with an FFT channel (VALIDATION-ONLY bonus experiment).

Question: does giving the CNN the image's frequency content EXPLICITLY help? The reproduced CNN sees
only pixels, through 3x3 filters and two poolings; a global property such as "how much energy is in
the highest frequencies of the whole image" (the trace Stage 4 found) is hard to build from small
local filters. The hybrid gets it as a 4th input channel.

Design (guide option 1: "4 channels - RGB + the log spectrum of the grayscale image"):
  input channels 1-3  RGB / 255, exactly as the Core CNN (to_input)
  input channel  4    the centred log-magnitude spectrum of the grayscale image - the SAME quantity
                      as the Stage 3/4 FFT features: Y = BT.601 grey (OpenCV's own values via a lookup table),
                      /255, fft2, fftshift, log(1 + |F|). Computed on the GPU per batch (torch.fft),
                      checked against src.features.fft.log_spectrum(preprocess(img)) in the tests.
                      Standardised per frequency position with the mean/std of the TRAINING images
                      (the DC term is ~6-7, the high frequencies ~0-2; without this the DC value
                      would dominate the channel). The 32x32 mean/std maps are stored IN the model
                      (buffers), so a saved model always normalises the same way.
  network             the reproduced CifakeCNN unchanged (2 x Conv 128 + MaxPool, one output) except
                      that the first convolution takes 4 channels instead of 3 (+1,152 weights).
  training            identical to Stage 5B: Keras-default Adam, batch 32, BCE, early stopping on
                      (clean) validation loss, patience 5, seeds 0/1/2 with the same initial-weight
                      seed and the same shuffle order (epoch_order) as the Core seeds.

Evaluation: the Stage 6 runner on the 10,000 VALIDATION images, all 12 conditions, Core CNN seeds 0-2
and hybrid seeds 0-2; the Core rows must equal the stored Stage 6.6 rows (sanity check). The hybrid
computes its spectrum from the DEGRADED pixels, like every detector.

RULES: never the CIFAKE test set; new weights only in Drive weights/bonus_b5/, results only in
results/bonus_b5/; Core weights and 8A files untouched.

Writes:
  Drive weights/bonus_b5/  hybrid_fft_seed{0,1,2}.pt, SHA256SUMS.txt, checkpoints/
  results/bonus_b5/  b5_models.json, b5_cnn_history.csv, b5_val_robustness.csv, b5_summary.csv/.md,
                     fig_b5_jpeg_curve.png (Core CNN vs hybrid, accuracy vs JPEG quality)

Run from the repo root on a T4 GPU runtime (~15-20 min; re-run the same line to resume):
    python -m src.bonus.b5_hybrid_fft
    python -m src.bonus.b5_hybrid_fft --smoke     # ~2 min on a small subset, writes to /tmp/b5_smoke only
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.attacks import all_attacks
from src.eval.metrics import write_rows
from src.eval.robustness import SEED_FILE, run_robustness
from src.models.cnn import (BATCH_SIZE, EVAL_BATCH, KERAS_ADAM, KERNEL_SIZE, CifakeCNN, check_images,
                            count_parameters, default_device, keras_init, load_cnn_detector, save_cnn, to_input)
from src.models.common import sha256_of, update_sha256sums
from src.models.train import WEIGHTS_DIR
from src.seeds import set_seed
from src.train import MAX_EPOCHS, PATIENCE, RESULTS, SEEDS, epoch_order, load_split_images

B5_DIR = "bonus_b5"
B5_WEIGHTS = WEIGHTS_DIR / B5_DIR
B5_RESULTS = RESULTS / B5_DIR
B5_FILE = "hybrid_fft_seed{}.pt"
B5_TITLE = "Bonus B5 — hybrid CNN with an FFT channel (validation-only experiment)"
B5_JPEG_LEVELS = ("100", "95", "90", "75", "50")


def check_b5_dir(path: Path) -> Path:
    path = Path(path)
    if path.name != B5_DIR:
        raise PermissionError(f"B5 writes only into a '{B5_DIR}' folder, not {path}")
    return path


# ---------------- the 4th channel ----------------

_GREY_LUT = {}


def _grey_lut(device) -> torch.Tensor:
    """OpenCV's RGB->GREY for every possible (R, G, B) as a 256^3 table (16 MB, built once per device).
    OpenCV rounds a fixed-point BT.601 sum with SIMD-specific details; a table copied from cv2 itself is
    the only way to be bit-identical to src.preprocess on the GPU."""
    key = str(device)
    if key not in _GREY_LUT:
        import cv2
        r, g, b = np.meshgrid(np.arange(256, dtype=np.uint8), np.arange(256, dtype=np.uint8),
                              np.arange(256, dtype=np.uint8), indexing="ij")
        rgb = np.stack([r, g, b], -1).reshape(-1, 1, 3)
        _GREY_LUT[key] = torch.from_numpy(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).reshape(-1).copy()).to(device)
    return _GREY_LUT[key]


def grey_bt601(batch: torch.Tensor) -> torch.Tensor:
    """uint8 (N, 32, 32, 3) -> float (N, 32, 32) in [0, 1], bit-identical to src.preprocess.preprocess."""
    x = batch.to(torch.int64)
    idx = (x[..., 0] << 16) | (x[..., 1] << 8) | x[..., 2]
    return _grey_lut(batch.device)[idx].float().div(255.0)


def log_spectrum_batch(batch: torch.Tensor) -> torch.Tensor:
    """uint8 (N, 32, 32, 3) -> (N, 32, 32) centred log(1 + |FFT|) of the grey image (= Stage 3 log_spectrum)."""
    F = torch.fft.fftshift(torch.fft.fft2(grey_bt601(batch)), dim=(-2, -1))
    return torch.log1p(F.abs())


def spectrum_stats(X: np.ndarray, device=None, batch: int = 5000):
    """Per-position mean and std (32x32 maps) of the log spectrum over training images."""
    device = device or default_device()
    s1 = torch.zeros(32, 32, dtype=torch.float64, device=device)
    s2 = torch.zeros_like(s1)
    for i in range(0, len(X), batch):
        s = log_spectrum_batch(torch.from_numpy(X[i:i + batch]).to(device)).double()
        s1 += s.sum(0)
        s2 += (s * s).sum(0)
    n = len(X)
    mean = s1 / n
    std = (s2 / n - mean * mean).clamp_min(1e-12).sqrt()
    return mean.float().cpu(), std.float().cpu()


class HybridCNN(CifakeCNN):
    """The reproduced CifakeCNN with a 4-channel first convolution (RGB + standardised log spectrum)."""

    def __init__(self, conv_filters=(128, 128), dense_units=(), in_size: int = 32, spec_mean=None, spec_std=None):
        super().__init__(conv_filters, dense_units, in_size)
        self.features[0] = nn.Conv2d(4, conv_filters[0], KERNEL_SIZE, stride=1, padding=0)
        keras_init(self)                              # Glorot / zeros for every layer, as the Core CNN
        self.config["in_channels"] = 4
        self.register_buffer("spec_mean", torch.zeros(32, 32) if spec_mean is None else spec_mean.clone())
        self.register_buffer("spec_std", torch.ones(32, 32) if spec_std is None else spec_std.clone())

    def make_input(self, batch: torch.Tensor) -> torch.Tensor:
        """uint8 (N, 32, 32, 3) on the model's device -> float (N, 4, 32, 32)."""
        rgb = to_input(batch)
        spec = (log_spectrum_batch(batch) - self.spec_mean) / self.spec_std
        return torch.cat([rgb, spec.unsqueeze(1)], dim=1)


def load_hybrid(path: Path, expected_sha256: str = None, device=None) -> HybridCNN:
    path = Path(path)
    if expected_sha256 is not None and sha256_of(path) != expected_sha256:
        raise ValueError(f"{path.name}: SHA-256 does not match the recorded value")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    model = HybridCNN(tuple(cfg["conv_filters"]), tuple(cfg["dense_units"]), cfg["in_size"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device if device is not None else default_device()).eval()


class HybridDetector:
    """Detector interface: name + predict_proba(uint8 (N, 32, 32, 3)) -> P(fake). The spectrum is
    computed from the pixels it receives (degraded pixels in the robustness runner)."""

    def __init__(self, model: HybridCNN, name: str, device=None, batch_size: int = EVAL_BATCH):
        self.device = torch.device(device) if device is not None else default_device()
        self.model = model.to(self.device).eval()
        self.name, self.batch_size = name, batch_size

    @torch.no_grad()
    def predict_proba(self, images) -> np.ndarray:
        images = check_images(images)
        out = []
        for i in range(0, len(images), self.batch_size):
            b = torch.from_numpy(images[i:i + self.batch_size]).to(self.device)
            out.append(torch.sigmoid(self.model(self.model.make_input(b))).double().cpu())
        return np.clip(torch.cat(out).numpy(), 0.0, 1.0) if out else np.empty(0)


# ---------------- training: the Stage 5B loop with the hybrid network ----------------

@torch.no_grad()
def evaluate_hybrid(model: HybridCNN, X: torch.Tensor, y: torch.Tensor, batch_size: int = 1000):
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total, correct = 0.0, 0
    for i in range(0, len(X), batch_size):
        z = model(model.make_input(X[i:i + batch_size]))
        total += loss_fn(z, y[i:i + batch_size].float()).item()
        correct += ((z >= 0).long() == y[i:i + batch_size]).sum().item()
    return total / len(X), correct / len(X)


def train_hybrid_seed(seed: int, X_tr, y_tr, X_va, y_va, weights_dir: Path, spec_mean, spec_std,
                      max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE, batch_size: int = BATCH_SIZE,
                      device=None, log=None) -> dict:
    """Same loop as src/train.py train_one_seed (same seed, shuffle order, optimiser, early stopping on
    validation loss, resumable checkpoint); only the network (4 input channels) differs."""
    device = torch.device(device) if device is not None else default_device()
    log = log or (lambda msg: print(msg, flush=True))
    weights_dir = check_b5_dir(weights_dir)
    best_path = weights_dir / B5_FILE.format(seed)
    ckpt_path = weights_dir / "checkpoints" / f"hybrid_fft_seed{seed}_last.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    if torch.cuda.is_available():
        torch.use_deterministic_algorithms(True, warn_only=True)
    model = HybridCNN(spec_mean=spec_mean, spec_std=spec_std).to(device)
    opt = torch.optim.Adam(model.parameters(), **KERAS_ADAM)
    loss_fn = nn.BCEWithLogitsLoss()
    state = {"epoch": 0, "best_val_loss": math.inf, "best_epoch": 0, "bad_epochs": 0,
             "stopped_early": False, "history": []}
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state = ck["state"]
        log(f"  B5 seed {seed}: resuming after epoch {state['epoch']} (best epoch {state['best_epoch']})")

    Xtr, ytr = torch.from_numpy(X_tr).to(device), torch.from_numpy(np.asarray(y_tr, dtype=np.int64)).to(device)
    Xva, yva = torch.from_numpy(X_va).to(device), torch.from_numpy(np.asarray(y_va, dtype=np.int64)).to(device)
    n = len(Xtr)
    for epoch in range(state["epoch"] + 1, max_epochs + 1):
        if state["stopped_early"]:
            break
        t0 = time.time()
        model.train()
        order = epoch_order(n, seed, epoch).to(device)
        run_loss, run_correct = 0.0, 0
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]
            z = model(model.make_input(Xtr[idx]))
            loss = loss_fn(z, ytr[idx].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(idx)
            run_correct += ((z.detach() >= 0).long() == ytr[idx]).sum().item()
        val_loss, val_acc = evaluate_hybrid(model, Xva, yva)
        improved = val_loss < state["best_val_loss"]
        if improved:
            state.update(best_val_loss=val_loss, best_epoch=epoch, bad_epochs=0)
            save_cnn(model, best_path, seed=seed, epoch=epoch, val_loss=val_loss, val_accuracy=val_acc)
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
        log(f"  B5 seed {seed} epoch {epoch:2d}: train loss {run_loss / n:.4f} acc {run_correct / n:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}{'  *best*' if improved else ''}  ({time.time() - t0:.0f} s)")
    reason = "early stopping" if state["stopped_early"] else f"max epochs ({max_epochs})"
    log(f"  B5 seed {seed}: done after {state['epoch']} epochs ({reason}); best epoch {state['best_epoch']}")
    return {"seed": seed, "epochs_run": state["epoch"], "best_epoch": state["best_epoch"],
            "best_val_loss": state["best_val_loss"], "history": state["history"], "file": best_path.name}


# ---------------- comparison ----------------

def b5_core_sanity(rows, stored_rows) -> int:
    stored = {(r["model"], r["attack"]): float(r["accuracy"]) for r in stored_rows}
    n = 0
    for r in rows:
        key = (r["model"], r["attack"])
        if key in stored:
            if abs(round(r["accuracy"], 4) - stored[key]) > 1e-9:
                raise AssertionError(f"Core row {key}: {r['accuracy']:.4f} here vs {stored[key]:.4f} stored")
            n += 1
    return n


def summarise_b5(rows):
    """Per (variant, attack): mean/std accuracy and drop vs clean over the 3 seeds."""
    groups = {}
    for r in rows:
        var = "hybrid" if r["model"].startswith("hybrid_fft_seed") else "core"
        groups.setdefault((var, r["attack"]), []).append(r)
    sd = (lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
    out = []
    for (var, attack), rs in groups.items():
        acc = [r["accuracy"] for r in rs]
        drop = [r["acc_drop_vs_clean"] for r in rs]
        out.append({"variant": var, "attack": attack, "n_models": len(rs), "accuracy_mean": float(np.mean(acc)),
                    "accuracy_std": sd(acc), "drop_mean": float(np.mean(drop)), "drop_std": sd(drop),
                    "auc_mean": float(np.mean([r["roc_auc"] for r in rs]))})
    return out


def b5_summary_markdown(summary, n_val: int) -> str:
    get = {(s["variant"], s["attack"]): s for s in summary}
    f = lambda s: f"{100 * s['accuracy_mean']:.2f} ± {100 * s['accuracy_std']:.2f}"
    lines = [f"## {B5_TITLE}", "",
             f"Accuracy (%) on the {n_val:,} VALIDATION images (never the test set), mean ± std of 3 seeds. "
             "core = reproduced CNN (RGB); hybrid = same CNN with the log spectrum as 4th input channel.", "",
             "| condition | Core CNN | Hybrid CNN | difference | Core AUC | Hybrid AUC |", "|---|---|---|---|---|---|"]
    for a in [atk.name for atk in all_attacks()]:
        c, h = get.get(("core", a)), get.get(("hybrid", a))
        if c and h:
            lines.append(f"| {a} | {f(c)} | {f(h)} | {100 * (h['accuracy_mean'] - c['accuracy_mean']):+.2f} | "
                         f"{c['auc_mean']:.4f} | {h['auc_mean']:.4f} |")
    c, h = get.get(("core", "jpeg_q50")), get.get(("hybrid", "jpeg_q50"))
    if c and h:
        lines += ["", f"Clean -> JPEG Q50 drop (points): Core {100 * c['drop_mean']:.2f} ± {100 * c['drop_std']:.2f}, "
                      f"Hybrid {100 * h['drop_mean']:.2f} ± {100 * h['drop_std']:.2f}"]
    return "\n".join(lines) + "\n"


def plot_b5(summary, out: Path, n_val: int) -> None:
    names = ["clean"] + [f"jpeg_q{q}" for q in B5_JPEG_LEVELS]
    get = {(s["variant"], s["attack"]): s for s in summary}
    xs = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for var, colour, marker, ls, face, label in (("core", "#00b894", "^", "-", "#00b894", "CNN (reproduced, RGB)"),
                                                 ("hybrid", "#6a4ce2", "D", "--", "white", "Hybrid CNN (RGB + FFT channel)")):
        ss = [get.get((var, a)) for a in names]
        if any(s is None for s in ss):
            continue
        y = np.array([100 * s["accuracy_mean"] for s in ss])
        e = np.array([100 * s["accuracy_std"] for s in ss])
        ax.errorbar(xs, y, yerr=e, color=colour, linestyle=ls, linewidth=2, marker=marker, markersize=9,
                    markerfacecolor=face, markeredgewidth=2, capsize=4, label=f"{label}, mean of 3 seeds")
        ax.annotate(f"{y[-1]:.1f}%", (xs[-1], y[-1]), textcoords="offset points", xytext=(10, 0),
                    va="center", fontsize=11, color="#191919")
    ax.set_xticks(xs, ["clean\n(orig. Q75)"] + [f"Q{q}" for q in B5_JPEG_LEVELS])
    ax.set_xlim(-0.3, len(xs) - 0.4)
    ax.set_xlabel("JPEG quality (lower = stronger compression)")
    ax.set_ylabel("validation accuracy (%)")
    ax.grid(axis="y", color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=11)
    ax.set_title(f"{B5_TITLE}\nAccuracy vs JPEG quality (validation, n = {n_val:,}; bars = ±1 std)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------- the B5 run ----------------

def main(seeds=SEEDS, weights_dir: Path = B5_WEIGHTS, results_dir: Path = B5_RESULTS,
         core_weights: Path = WEIGHTS_DIR, core_results: Path = RESULTS, max_epochs: int = MAX_EPOCHS,
         patience: int = PATIENCE, subset=None):
    """subset=(n_train, n_val) only for the smoke run (never with the real folders)."""
    weights_dir, results_dir = check_b5_dir(weights_dir), check_b5_dir(results_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    device = default_device()
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print("loading train + val images (never test) ...", flush=True)
    X_tr, y_tr = load_split_images("train")
    X_va, y_va = load_split_images("val")
    if subset is not None:
        rng = np.random.default_rng(0)
        tr = np.sort(rng.choice(len(y_tr), subset[0], replace=False))
        va = np.sort(rng.choice(len(y_va), subset[1], replace=False))
        X_tr, y_tr, X_va, y_va = X_tr[tr], y_tr[tr], X_va[va], y_va[va]
    mean, std = spectrum_stats(X_tr, device)              # training images only
    print(f"train {len(y_tr)}, val {len(y_va)}; spectrum stats from train: DC mean {mean[16, 16]:.2f}, "
          f"corner mean {mean[0, 0]:.2f}; parameters core {count_parameters(CifakeCNN())} -> hybrid "
          f"{count_parameters(HybridCNN())}", flush=True)

    summaries = [train_hybrid_seed(s, X_tr, y_tr, X_va, y_va, weights_dir, mean, std, max_epochs, patience,
                                   device=device) for s in seeds]
    hashes = {sm["file"]: sha256_of(weights_dir / sm["file"]) for sm in summaries}
    update_sha256sums(weights_dir, hashes)
    write_rows(results_dir / "b5_cnn_history.csv", [h for sm in summaries for h in sm["history"]], replace_all=True)

    detectors = [load_cnn_detector(core_weights, core_results, seed=s, device=device) for s in seeds]
    detectors += [HybridDetector(load_hybrid(weights_dir / B5_FILE.format(s), hashes[B5_FILE.format(s)], device),
                                 f"hybrid_fft_seed{s}", device) for s in seeds]
    print(f"\nrobustness on VALIDATION ({len(y_va)} images): {[d.name for d in detectors]}", flush=True)
    rows = run_robustness(detectors, X_va, y_va, split="val")
    write_rows(results_dir / "b5_val_robustness.csv", rows, replace_all=True)
    if subset is None:
        with open(Path(core_results) / SEED_FILE, newline="") as f:
            n = b5_core_sanity(rows, list(csv.DictReader(f)))
        print(f"sanity: {n} Core rows identical to the stored Stage 6.6 rows -> OK")
    else:
        print("sanity vs stored Core rows skipped (smoke subset)")

    summary = summarise_b5(rows)
    write_rows(results_dir / "b5_summary.csv", summary, replace_all=True)
    md = b5_summary_markdown(summary, len(y_va))
    (results_dir / "b5_summary.md").write_text(md)
    plot_b5(summary, results_dir / "fig_b5_jpeg_curve.png", len(y_va))
    (results_dir / "b5_models.json").write_text(json.dumps({
        "experiment": B5_TITLE, "split": "val", "n_val": len(y_va), "test_set_used": False,
        "input": "RGB/255 + standardised log(1+|fftshift(fft2(BT.601 grey/255))|), per-position train mean/std",
        "architecture": HybridCNN().config, "parameters": count_parameters(HybridCNN()),
        "core_parameters": count_parameters(CifakeCNN()),
        "settings": "identical to Stage 5B (src/train.py)", "max_epochs": max_epochs, "patience": patience,
        "seeds": {str(sm["seed"]): {"file": sm["file"], "sha256": hashes[sm["file"]], "best_epoch": sm["best_epoch"],
                                    "epochs_run": sm["epochs_run"], "best_val_loss": sm["best_val_loss"]}
                  for sm in summaries},
        "subset": list(subset) if subset else None}, indent=1))
    print("\n" + md)
    print("wrote", results_dir, "and", weights_dir)
    return rows, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bonus B5: hybrid CNN with an FFT channel, validation only.")
    ap.add_argument("--smoke", action="store_true", help="2,000 train / 1,000 val, 2 epochs, /tmp/b5_smoke only")
    a = ap.parse_args()
    if a.smoke:
        main(weights_dir=Path("/tmp/b5_smoke/weights") / B5_DIR, results_dir=Path("/tmp/b5_smoke/results") / B5_DIR,
             max_epochs=2, subset=(2000, 1000))
    else:
        main()
