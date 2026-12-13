"""Stage 5B.3-5B.4: train the CIFAKE CNN (src/models/cnn.py) with 3 seeds and report it on validation.

(This is the CNN trainer, at the path the guide gives. The Stage 5A runner for the baseline and
the SVM is a different file: src/models/train.py.)

Per seed:
  - set_seed(seed) before the network is built, so the initial weights depend only on the seed
  - the 90,000 training images, shuffled every epoch in an order that depends only on
    (seed, epoch) -> a resumed run sees exactly the same batches as an uninterrupted one
  - Adam with the Keras defaults, batch 32, binary cross-entropy (paper; Keras defaults for
    everything the paper leaves out, see docs/paper_settings.md)
  - after every epoch: validation loss + accuracy on the 10,000 validation images
  - EARLY STOPPING on validation loss (the paper chose networks by loss): stop when it has not
    improved for PATIENCE epochs, at most MAX_EPOCHS. The weights of the best epoch are kept
    (like Keras EarlyStopping(restore_best_weights=True)) -> Drive weights/cnn_seed{s}.pt
  - after every epoch a resumable checkpoint -> Drive weights/checkpoints/cnn_seed{s}_last.pt
    (model + optimizer + early-stopping state + history). Re-running the same command after a
    Colab disconnect continues from the last finished epoch, so at most one epoch is lost.

After all seeds (5B.4):
  results/cnn_val.csv       one row per seed + mean and std rows (shared metrics, threshold 0.5)
  results/cnn_history.csv   per seed and epoch: train loss/acc, val loss/acc
  results/cnn_models.json   architecture, settings, per-seed file + SHA-256 + best epoch, reference seed
  results/fig_cnn_training.png  validation loss/accuracy curves of the 3 seeds
  results/val_results.csv   + row model=cnn_reference, split=val (scored through CNNDetector,
                            the same path the Stage 6 runner uses, so 6.6's sanity check matches)
  Drive weights/SHA256SUMS.txt  + the 3 .pt files (other lines kept)
Reference checkpoint (D10) = the seed with the MEDIAN validation accuracy.

TEST RULE: train and validation only; load_split_images refuses split="test".

Run from the repo root on a T4 GPU runtime:
    python -m src.train                    # 3 seeds; re-run the same line to resume
    python -m src.train --smoke            # 2-minute check on a small subset, writes to /tmp only
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # needed for deterministic cuBLAS

import numpy as np
import torch
import torch.nn as nn

from src.eval.metrics import compute_metrics, write_rows
from src.models.cnn import (BATCH_SIZE, CNN_MANIFEST, CNN_NAME, KERAS_ADAM, CNNDetector, CifakeCNN,
                            count_parameters, default_device, load_cnn, load_cnn_detector, save_cnn, to_input)
from src.models.common import load_images, sha256_of, update_sha256sums
from src.seeds import set_seed
from src.split import load_split

RESULTS = Path(__file__).resolve().parent.parent / "results"
SHARED_DIR = Path("/content/drive/MyDrive/ai-image-detector-shared")
WEIGHTS_DIR = SHARED_DIR / "weights"
SEEDS = (0, 1, 2)
MAX_EPOCHS = 50          # ASSUMED upper limit (the paper states no epoch count)
PATIENCE = 5             # ASSUMED: stop after 5 epochs without a lower validation loss
PAPER_ACCURACY = 0.9298


def load_split_images(split: str):
    """uint8 images (N, 32, 32, 3) + labels (N,) of a train/val split. Never test (Stage 8A only)."""
    if split not in ("train", "val"):
        raise PermissionError(f"CNN training/validation uses train and val only, not {split!r} (test = Stage 8A)")
    items = load_split(split)
    return load_images(items), np.array([label for _, label in items], dtype=np.int64)


def epoch_order(n: int, seed: int, epoch: int) -> torch.Tensor:
    """Shuffle order for one epoch, a function of (seed, epoch) only - this is what makes a
    resumed run identical to an uninterrupted one without saving random-generator states."""
    g = torch.Generator().manual_seed(seed * 1000 + epoch)
    return torch.randperm(n, generator=g)


@torch.no_grad()
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor, batch_size: int = 1000):
    """Mean binary cross-entropy and accuracy (threshold 0.5 on P(fake)) on uint8 tensors."""
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total, correct = 0.0, 0
    for i in range(0, len(X), batch_size):
        z = model(to_input(X[i:i + batch_size]))
        yb = y[i:i + batch_size].float()
        total += loss_fn(z, yb).item()
        correct += ((z >= 0).long() == y[i:i + batch_size]).sum().item()   # z >= 0  <=>  P(fake) >= 0.5
    return total / len(X), correct / len(X)


def train_one_seed(seed: int, X_tr, y_tr, X_va, y_va, weights_dir: Path, max_epochs: int = MAX_EPOCHS,
                   patience: int = PATIENCE, batch_size: int = BATCH_SIZE, device=None, log=None,
                   conv_filters=None, dense_units=None) -> dict:
    """Train (or resume) one seed. X_*: uint8 (N, 32, 32, 3) numpy arrays, y_*: 0/1 labels.
    Returns a summary dict; the best weights are in weights_dir/cnn_seed{seed}.pt."""
    device = torch.device(device) if device is not None else default_device()
    log = log or (lambda msg: print(msg, flush=True))
    weights_dir = Path(weights_dir)
    best_path = weights_dir / f"cnn_seed{seed}.pt"
    ckpt_path = weights_dir / "checkpoints" / f"cnn_seed{seed}_last.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    set_seed(seed)                                    # initial weights depend on the seed only
    if torch.cuda.is_available():
        torch.use_deterministic_algorithms(True, warn_only=True)
    arch = {} if conv_filters is None else {"conv_filters": conv_filters, "dense_units": dense_units or ()}
    model = CifakeCNN(**arch).to(device)
    opt = torch.optim.Adam(model.parameters(), **KERAS_ADAM)
    loss_fn = nn.BCEWithLogitsLoss()                  # sigmoid + binary cross-entropy (paper)
    state = {"epoch": 0, "best_val_loss": math.inf, "best_epoch": 0, "bad_epochs": 0,
             "stopped_early": False, "history": []}
    if ckpt_path.exists():                            # RESUME after a disconnect
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state = ck["state"]
        log(f"  seed {seed}: resuming after epoch {state['epoch']} (best epoch {state['best_epoch']}, "
            f"val loss {state['best_val_loss']:.4f})")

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
            z = model(to_input(Xtr[idx]))
            loss = loss_fn(z, ytr[idx].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(idx)
            run_correct += ((z.detach() >= 0).long() == ytr[idx]).sum().item()
        val_loss, val_acc = evaluate(model, Xva, yva)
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
        tmp = ckpt_path.with_suffix(".pt.tmp")       # atomic write: never a half-written checkpoint
        torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer": opt.state_dict(), "state": state}, tmp)
        tmp.replace(ckpt_path)
        log(f"  seed {seed} epoch {epoch:2d}: train loss {run_loss / n:.4f} acc {run_correct / n:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}{'  *best*' if improved else ''}  ({time.time() - t0:.0f} s)")
    reason = "early stopping" if state["stopped_early"] else f"max epochs ({max_epochs})"
    log(f"  seed {seed}: done after {state['epoch']} epochs ({reason}); best epoch {state['best_epoch']}, "
        f"val loss {state['best_val_loss']:.4f}")
    return {"seed": seed, "epochs_run": state["epoch"], "best_epoch": state["best_epoch"],
            "best_val_loss": state["best_val_loss"], "stopped_early": state["stopped_early"],
            "history": state["history"], "file": best_path.name}


def classify_d9(mean_accuracy: float, paper: float = PAPER_ACCURACY) -> str:
    """D9: within 3 points = reproduced; 3-6 points below = partially reproduced (gap explained);
    more than 6 points below = re-check settings before the freeze."""
    gap = 100 * (paper - mean_accuracy)
    if gap <= 3:
        return "reproduced"
    if gap <= 6:
        return "partially reproduced"
    return "not reproduced - re-check settings before the freeze"


def median_seed(accuracy_by_seed: dict) -> int:
    """D10: the seed with the median validation accuracy (ties broken by the lower seed number)."""
    ranked = sorted(accuracy_by_seed, key=lambda s: (accuracy_by_seed[s], s))
    return ranked[len(ranked) // 2]


def plot_history(history, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, s in enumerate(sorted({h["seed"] for h in history})):
        hs = [h for h in history if h["seed"] == s]
        ep = [h["epoch"] for h in hs]
        axes[0].plot(ep, [h["train_loss"] for h in hs], color=colours[k % 4], linestyle="--", linewidth=1.5)
        axes[0].plot(ep, [h["val_loss"] for h in hs], color=colours[k % 4], linewidth=2, label=f"seed {s}")
        axes[1].plot(ep, [100 * h["val_accuracy"] for h in hs], color=colours[k % 4], linewidth=2, label=f"seed {s}")
    axes[0].set(xlabel="epoch", ylabel="binary cross-entropy", title="Loss (solid = validation, dashed = train)")
    axes[1].set(xlabel="epoch", ylabel="validation accuracy (%)", title="Validation accuracy")
    axes[1].axhline(100 * PAPER_ACCURACY, color="#999999", linestyle="--", linewidth=1)
    axes[1].text(0.02, 100 * PAPER_ACCURACY + 0.1, "paper 92.98% (test)", color="#666666", fontsize=10,
                 transform=axes[1].get_yaxis_transform())
    for ax in axes:
        ax.grid(color="#e5e5e5")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(seeds=SEEDS, weights_dir: Path = WEIGHTS_DIR, results_dir: Path = RESULTS,
         max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE, subset=None):
    """5B.3 + 5B.4. subset=(n_train, n_val) only for the smoke run (never with the real dirs)."""
    weights_dir, results_dir = Path(weights_dir), Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    device = default_device()
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print("loading train + val images ...", flush=True)
    X_tr, y_tr = load_split_images("train")
    X_va, y_va = load_split_images("val")
    if subset is not None:                             # smoke run: a balanced slice, nothing else changes
        rng = np.random.default_rng(0)
        tr = np.sort(rng.choice(len(y_tr), subset[0], replace=False))
        va = np.sort(rng.choice(len(y_va), subset[1], replace=False))
        X_tr, y_tr, X_va, y_va = X_tr[tr], y_tr[tr], X_va[va], y_va[va]
    print(f"train {len(y_tr)} (FAKE {int(y_tr.sum())}), val {len(y_va)} (FAKE {int(y_va.sum())}); "
          f"network: {count_parameters(CifakeCNN())} parameters")

    summaries = [train_one_seed(s, X_tr, y_tr, X_va, y_va, weights_dir, max_epochs, patience, device=device)
                 for s in seeds]

    # ---- 5B.4: score every seed's best weights with the shared metrics (through CNNDetector) ----
    hashes, rows, acc = {}, [], {}
    for sm in summaries:
        path = weights_dir / sm["file"]
        hashes[sm["file"]] = sha256_of(path)
        det = CNNDetector(load_cnn(path, hashes[sm["file"]], device), f"cnn_seed{sm['seed']}", device)
        m = compute_metrics(y_va, det.predict_proba(X_va))
        acc[sm["seed"]] = m["accuracy"]
        rows.append({"model": det.name, "split": "val", "n": len(y_va), **m, "seed": sm["seed"],
                     "best_epoch": sm["best_epoch"], "epochs_run": sm["epochs_run"],
                     "best_val_loss": sm["best_val_loss"], "sha256": hashes[sm["file"]][:12]})
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    for stat, fn in (("mean", np.mean), ("std", lambda v: np.std(v, ddof=1) if len(v) > 1 else 0.0)):
        rows.append({"model": f"cnn_{stat}", "split": "val", "n": len(y_va),
                     **{k: float(fn([r[k] for r in rows[:len(summaries)]])) for k in keys}})
    ref = median_seed(acc)
    write_rows(results_dir / "cnn_val.csv", rows, replace_all=True)
    hist = [h for sm in summaries for h in sm["history"]]
    write_rows(results_dir / "cnn_history.csv", hist, replace_all=True)
    plot_history(hist, results_dir / "fig_cnn_training.png")

    info = {"torch_version": torch.__version__, "device": str(device),
            "architecture": CifakeCNN().config, "parameters": count_parameters(CifakeCNN()),
            "settings": {"batch_size": BATCH_SIZE, "adam": {**KERAS_ADAM, "betas": list(KERAS_ADAM["betas"])},
                         "loss": "BCEWithLogitsLoss", "init": "glorot_uniform / zeros (Keras)",
                         "normalisation": "x / 255", "max_epochs": max_epochs, "patience": patience,
                         "early_stopping_on": "val_loss", "eval_batch": 1000,
                         "subset": list(subset) if subset else None},
            "seeds": {str(sm["seed"]): {"file": sm["file"], "sha256": hashes[sm["file"]],
                                        "best_epoch": sm["best_epoch"], "epochs_run": sm["epochs_run"],
                                        "val_accuracy": acc[sm["seed"]]} for sm in summaries},
            "reference_seed": ref}
    (results_dir / CNN_MANIFEST).write_text(json.dumps(info, indent=1))
    update_sha256sums(weights_dir, hashes)

    # ---- reference checkpoint row in val_results.csv, reloaded from disk exactly as Stage 6.6 will ----
    det_ref = load_cnn_detector(weights_dir, results_dir, device=device)
    m_ref = compute_metrics(y_va, det_ref.predict_proba(X_va))
    assert abs(m_ref["accuracy"] - acc[ref]) < 1e-12, "reloaded reference model disagrees with its seed row"
    write_rows(results_dir / "val_results.csv", [{"model": CNN_NAME, "split": "val", "n": len(y_va), **m_ref}])

    mean, std = rows[-2]["accuracy"], rows[-1]["accuracy"]
    print("\nvalidation results (threshold 0.5 on P(fake), positive = FAKE):")
    for r in rows:
        print(f"  {r['model']:10s} acc {r['accuracy']:.4f}  prec {r['precision']:.4f}  rec {r['recall']:.4f}  "
              f"F1 {r['f1']:.4f}  AUC {r['roc_auc']:.4f}" + (f"  best epoch {r['best_epoch']}" if "best_epoch" in r else ""))
    print(f"\nreference checkpoint (median val accuracy, D10): seed {ref} -> {CNN_NAME} row added to val_results.csv")
    print(f"5B.5: mean val accuracy {100 * mean:.2f} +/- {100 * std:.2f}% vs paper {100 * PAPER_ACCURACY:.2f}% "
          f"(gap {100 * (PAPER_ACCURACY - mean):+.2f} points) -> D9: {classify_d9(mean)}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 5B: train the CIFAKE CNN on train/val (never test).")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR)
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--smoke", action="store_true",
                    help="2,000 train / 1,000 val images, 2 epochs, writes to /tmp/cnn_smoke only")
    a = ap.parse_args()
    if a.smoke:
        main(a.seeds, Path("/tmp/cnn_smoke/weights"), Path("/tmp/cnn_smoke/results"), 2, a.patience, (2000, 1000))
    else:
        main(a.seeds, a.weights_dir, RESULTS, a.max_epochs, a.patience)
