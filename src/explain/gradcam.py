"""Stage 7: Grad-CAM for the reference CNN (seed 0, D10), written by hand with hooks.

Grad-CAM (Selvaraju et al., ICCV 2017) answers "which parts of the image made the network
choose this class?" in four steps, for the LAST convolutional layer (here: the ReLU output
after the second conv, 128 maps of 13x13 - `CifakeCNN.gradcam_layer`):
  1. forward pass; a forward hook stores the activations A_k (k = 1..128 maps)
  2. backward pass from the class score; a tensor hook stores dScore/dA_k
  3. weight of map k  alpha_k = mean over the 13x13 positions of dScore/dA_k
     (global average pooling of the gradient = "how much does this map matter for the class")
  4. CAM = ReLU( sum_k alpha_k * A_k )  -> 13x13, upsampled to 32x32 with each cell placed at
     the centre of its receptive field (src/explain/geometry.py: cell j -> pixel 2j + 3.5, linear
     in between, nearest cell outside 3.5..27.5), divided by its maximum so each map lies in [0, 1].
     P3-1 fix: plain bilinear resizing (F.interpolate) stretched the map ~3 px outward per side.
The ReLU keeps only regions that push the score UP for the chosen class.

Class score = the LOGIT, not the probability (7.1): the network has one output z = logit of
FAKE, so score(FAKE) = z and score(REAL) = -z (the logit of REAL is -z because
P(real) = 1 - sigmoid(z) = sigmoid(-z)). The probability saturates near 0 and 1, so its
gradient vanishes for confident images and the map would be almost empty.
Which class: for the grid (7.2) the PREDICTED class (what the network used for its own
decision, also for the misclassified images); for the per-class means (7.3) each image's TRUE
class, over all 10,000 validation images.

RESOLUTION LIMIT: the last conv map is 13x13, so one CAM cell covers about 2.5 x 2.5 input
pixels and overlaps its neighbours (receptive field 8x8). Details finer than that cannot be
located; the upsampling only smooths, it adds no detail. Pixels 0-3 and 28-31 lie outside every
cell centre and simply repeat the nearest cell.

Writes (validation only):
  results/fig_gradcam.png        7.2 16 correct REAL, 16 correct FAKE, 16 misclassified, image + overlay
  results/fig_gradcam_mean.png   7.3 mean map per class (32x32 and native 13x13) + FAKE - REAL difference
  results/gradcam_stats.csv      per group: n, mean P(fake), share of CAM mass in the centre 16x16
  results/gradcam_selection.csv  the 48 images shown (path, label, P(fake), group)
Run from the repo root (T4 GPU or CPU, ~1 min):
    python -m src.explain.gradcam
"""
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.explain.geometry import cell_centres, resize_matrix
from src.eval.metrics import write_rows
from src.models.cnn import CifakeCNN, check_images, load_cnn_detector, to_input
from src.models.common import load_images
from src.split import load_split

RESULTS = Path(__file__).resolve().parents[2] / "results"
GRADCAM_WEIGHTS = Path("/content/drive/MyDrive/ai-image-detector-shared/weights")
N_PER_GROUP = 16
SELECTION_SEED = 42
CENTRE = slice(8, 24)            # central 16x16 of 32x32 = 25% of the area


class GradCAM:
    """Hooks the given layer of a CifakeCNN; call it on uint8 images to get (N, 32, 32) maps."""

    def __init__(self, model: CifakeCNN, layer: torch.nn.Module = None):
        self.model = model.eval()
        self.layer = layer if layer is not None else model.gradcam_layer
        self.device = next(model.parameters()).device
        self._acts = None
        self._grads = None
        cfg = getattr(model, "config", {"conv_filters": [128, 128], "in_size": 32})
        # (32, 13) receptive-field-aligned resize matrix (see src/explain/geometry.py)
        self._resize = torch.from_numpy(resize_matrix(cell_centres(len(cfg["conv_filters"]), cfg["in_size"]),
                                                      cfg["in_size"])).float().to(self.device)

    def _forward_hook(self, module, inputs, output):
        self._acts = output                                         # (N, 128, 13, 13)
        output.register_hook(lambda g: setattr(self, "_grads", g))  # dScore/dA, filled on backward

    def maps(self, images, target: str = "predicted", labels=None, batch_size: int = 500,
             upsample: bool = True):
        """images: uint8 (N, 32, 32, 3). target: 'predicted', 'true' (needs labels), 'fake' or 'real'.
        Returns (cams (N, 32, 32) or (N, 13, 13) in [0, 1], logits (N,))."""
        images = check_images(images)
        if target == "true" and labels is None:
            raise ValueError("target='true' needs labels")
        cams, logits = [], []
        handle = self.layer.register_forward_hook(self._forward_hook)
        try:
            for i in range(0, len(images), batch_size):
                x = to_input(torch.from_numpy(images[i:i + batch_size]).to(self.device))
                with torch.enable_grad():
                    z = self.model(x)                               # logit of FAKE, (n,)
                    if target == "predicted":
                        sign = torch.where(z >= 0, 1.0, -1.0)
                    elif target == "true":
                        lab = torch.as_tensor(np.asarray(labels[i:i + batch_size]), device=z.device)
                        sign = torch.where(lab == 1, 1.0, -1.0)
                    elif target in ("fake", "real"):
                        sign = torch.full_like(z, 1.0 if target == "fake" else -1.0)
                    else:
                        raise ValueError(f"unknown target {target!r}")
                    score = sign * z                                # class logit per image
                    self.model.zero_grad(set_to_none=True)
                    # images do not interact (no batch norm), so the gradient of the SUM is
                    # each image's own gradient - one backward pass for the whole batch
                    score.sum().backward()
                A, G = self._acts.detach(), self._grads.detach()
                alpha = G.mean(dim=(2, 3), keepdim=True)            # (n, 128, 1, 1)
                cam = F.relu((alpha * A).sum(dim=1, keepdim=True))  # (n, 1, 13, 13)
                cam = cam[:, 0]                                     # (n, 13, 13)
                if upsample:                                        # each cell at its receptive-field centre
                    cam = torch.einsum("xi,nij,yj->nxy", self._resize, cam, self._resize)
                peak = cam.flatten(1).max(dim=1).values.clamp_min(1e-12)[:, None, None]
                cams.append((cam / peak).cpu().numpy())
                logits.append(z.detach().cpu().numpy())
        finally:
            handle.remove()                                         # never leave a hook behind
            self._acts = self._grads = None
        return np.concatenate(cams), np.concatenate(logits)


def centre_share(cams: np.ndarray) -> np.ndarray:
    """Share of each map's total CAM mass that lies in the central 16x16 (25% of the area).
    0.25 = spread evenly; > 0.25 = concentrated on the centre (where CIFAR objects usually are);
    < 0.25 = concentrated on the border/background."""
    total = cams.sum(axis=(1, 2))
    return np.where(total > 0, cams[:, CENTRE, CENTRE].sum(axis=(1, 2)) / np.maximum(total, 1e-12), np.nan)


def select_groups(labels: np.ndarray, pred: np.ndarray, n: int = N_PER_GROUP, seed: int = SELECTION_SEED):
    """Fixed random choice (seed 42) of n correct REAL, n correct FAKE and n misclassified images.
    The misclassified group is half REAL-called-FAKE, half FAKE-called-REAL when possible."""
    rng = np.random.default_rng(seed)
    pick = lambda idx, k: np.sort(rng.choice(idx, size=min(k, len(idx)), replace=False))
    wrong_r = np.flatnonzero((labels == 0) & (pred == 1))
    wrong_f = np.flatnonzero((labels == 1) & (pred == 0))
    k_r = min(n // 2, len(wrong_r))
    return {"correct_real": pick(np.flatnonzero((labels == 0) & (pred == 0)), n),
            "correct_fake": pick(np.flatnonzero((labels == 1) & (pred == 1)), n),
            "misclassified": np.concatenate([pick(wrong_r, k_r), pick(wrong_f, n - k_r)])}


def plot_grid(images, cams, probs, labels, groups, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    titles = {"correct_real": "correct\nREAL", "correct_fake": "correct\nFAKE", "misclassified": "mis-\nclassified"}
    n = max(len(v) for v in groups.values())
    fig, axes = plt.subplots(2 * len(groups), n, figsize=(1.15 * n + 1.2, 1.45 * 2 * len(groups) + 1.0))
    for g, (name, idx) in enumerate(groups.items()):
        for j in range(n):
            a_img, a_cam = axes[2 * g, j], axes[2 * g + 1, j]
            for a in (a_img, a_cam):
                a.set_xticks([]); a.set_yticks([])
                for s in a.spines.values():
                    s.set_visible(False)
            if j >= len(idx):
                continue
            i = idx[j]
            a_img.imshow(images[i], interpolation="nearest")
            a_cam.imshow(images[i], interpolation="nearest")
            a_cam.imshow(cams[i], cmap="jet", alpha=0.5, vmin=0, vmax=1, interpolation="bilinear")
            true = "FAKE" if labels[i] == 1 else "REAL"
            a_img.set_title(f"{true} {probs[i]:.2f}", fontsize=7, pad=2)
        axes[2 * g, 0].set_ylabel(f"{titles[name]}\nimage", fontsize=9, fontweight="bold", rotation=0,
                                  ha="right", va="center", labelpad=8)
        axes[2 * g + 1, 0].set_ylabel("Grad-CAM\noverlay", fontsize=9, rotation=0, ha="right", va="center", labelpad=8)
    fig.suptitle("Grad-CAM of the reference CNN (seed 0), validation images. Title = true label and P(fake); "
                 "map = class the CNN predicted", fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.93, bottom=0.01, wspace=0.08, hspace=0.35)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_means(mean32: dict, mean13: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4))
    diff32, diff13 = mean32["FAKE"] - mean32["REAL"], mean13["FAKE"] - mean13["REAL"]
    for r, (maps, diff, res) in enumerate(((mean32, diff32, "32x32 (upsampled)"), (mean13, diff13, "13x13 (native)"))):
        vmax = max(m.max() for m in maps.values())
        for c, cls in enumerate(("REAL", "FAKE")):
            im = axes[r, c].imshow(maps[cls], cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
            axes[r, c].set_title(f"mean Grad-CAM, true {cls}\n{res}", fontsize=11)
            fig.colorbar(im, ax=axes[r, c], fraction=0.046)
        lim = float(np.abs(diff).max()) or 1.0
        im = axes[r, 2].imshow(diff, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        axes[r, 2].set_title(f"FAKE - REAL\n{res}", fontsize=11)
        fig.colorbar(im, ax=axes[r, 2], fraction=0.046)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Mean Grad-CAM per class, all 10,000 validation images (class logit of the TRUE class)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(weights_dir: Path = GRADCAM_WEIGHTS, results_dir: Path = RESULTS, root=None):
    results_dir = Path(results_dir)
    items = load_split("val") if root is None else load_split("val", root=root)   # never test
    images = load_images(items)
    labels = np.array([l for _, l in items])
    det = load_cnn_detector(weights_dir, results_dir)            # reference checkpoint, SHA-256 checked
    probs = det.predict_proba(images)                            # same path as val_results.csv
    pred = (probs >= 0.5).astype(int)
    print(f"reference CNN on {len(labels)} val images: accuracy {np.mean(pred == labels):.4f} "
          f"(must equal cnn_reference in val_results.csv)")
    cam = GradCAM(det.model)

    # 7.2 grid: predicted class
    groups = select_groups(labels, pred)
    chosen = np.concatenate(list(groups.values()))
    cams_sel, _ = cam.maps(images[chosen], target="predicted")
    cams_grid = np.zeros((len(labels), 32, 32), dtype=np.float32)
    cams_grid[chosen] = cams_sel
    plot_grid(images, cams_grid, probs, labels, groups, results_dir / "fig_gradcam.png")
    sel_rows = [{"group": g, "index": int(i), "path": str(Path(items[i][0]).relative_to(Path(items[i][0]).parents[2])),
                 "label": int(labels[i]), "p_fake": float(probs[i])} for g, idx in groups.items() for i in idx]
    write_rows(results_dir / "gradcam_selection.csv", sel_rows, replace_all=True)

    # 7.3 means over ALL val images: true class; also native 13x13
    cams_true, _ = cam.maps(images, target="true", labels=labels)
    cams13, _ = cam.maps(images, target="true", labels=labels, upsample=False)
    mean32 = {c: cams_true[labels == k].mean(axis=0) for c, k in (("REAL", 0), ("FAKE", 1))}
    mean13 = {c: cams13[labels == k].mean(axis=0) for c, k in (("REAL", 0), ("FAKE", 1))}
    plot_means(mean32, mean13, results_dir / "fig_gradcam_mean.png")

    # numbers for 7.4: where is the CAM mass? (centre 16x16 = 25% of the area)
    share = centre_share(cams_true)
    share_pred = centre_share(cam.maps(images, target="predicted")[0])
    safe_mean = lambda v: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    stats = []
    masks = {"all_real": labels == 0, "all_fake": labels == 1,
             "correct_real": (labels == 0) & (pred == 0), "correct_fake": (labels == 1) & (pred == 1),
             "real_called_fake": (labels == 0) & (pred == 1), "fake_called_real": (labels == 1) & (pred == 0)}
    for name, m in masks.items():
        stats.append({"group": name, "n": int(m.sum()), "mean_p_fake": float(probs[m].mean()) if m.any() else float("nan"),
                      "centre_share_true_class": safe_mean(share[m]),
                      "centre_share_predicted_class": safe_mean(share_pred[m]),
                      "empty_maps": int(np.sum(cams_true[m].max(axis=(1, 2)) == 0))})
    write_rows(results_dir / "gradcam_stats.csv", stats, replace_all=True)
    print("\nGrad-CAM statistics (centre share: 0.25 = even, > 0.25 = centre/object, < 0.25 = border/background):")
    for s in stats:
        print(f"  {s['group']:17s} n {s['n']:5d}  mean P(fake) {s['mean_p_fake']:.3f}  centre share true-class "
              f"{s['centre_share_true_class']:.3f}  predicted-class {s['centre_share_predicted_class']:.3f}  "
              f"empty maps {s['empty_maps']}")
    peak = {c: np.unravel_index(np.argmax(m), m.shape) for c, m in mean13.items()}
    print(f"mean 13x13 map peak (row, col): REAL {tuple(int(v) for v in peak['REAL'])}, FAKE {tuple(int(v) for v in peak['FAKE'])}")
    for c, m in mean13.items():
        print(f"mean 13x13 map {c}: top row {m[0].mean():.3f}, middle row {m[6].mean():.3f}, bottom row {m[12].mean():.3f}, "
              f"left col {m[:, 0].mean():.3f}, centre col {m[:, 6].mean():.3f}, right col {m[:, 12].mean():.3f}")
    print("misclassified shown:", {g: len(v) for g, v in groups.items()})
    print("wrote fig_gradcam.png, fig_gradcam_mean.png, gradcam_stats.csv, gradcam_selection.csv to", results_dir)
    return stats


if __name__ == "__main__":
    main()
