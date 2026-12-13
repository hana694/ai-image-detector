"""Stage 1.2 + 1.4: file counts -> results/data_stats.csv, sample grid -> results/fig_samples.png.

Run from the repo root:  python -m src.data_stats
Test files are only COUNTED (directory listing); no test image is opened.
The grid uses the train split only.
"""
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt

from src.data import CLASSES, DATA_ROOT, count_files, list_files, load_items
from src.seeds import set_seed

RESULTS = Path(__file__).resolve().parent.parent / "results"
EXPECTED = {("train", "REAL"): 50_000, ("train", "FAKE"): 50_000,
            ("test", "REAL"): 10_000, ("test", "FAKE"): 10_000}


def write_counts(root: Path = DATA_ROOT, out: Path = RESULTS / "data_stats.csv") -> bool:
    """Write one row per (split, class); return True only if every count matches the paper."""
    rows, all_ok = [], True
    for split in ("train", "test"):
        counts = count_files(split, root)
        for class_name, label in CLASSES.items():
            n, exp = counts[class_name], EXPECTED[(split, class_name)]
            all_ok &= (n == exp)
            rows.append({"split": split, "class": class_name, "label": label,
                         "n_files": n, "expected": exp, "match": n == exp})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['split']:5s} {r['class']:4s} {r['n_files']:>6d} / {r['expected']:>6d}  "
              f"{'OK' if r['match'] else 'MISMATCH'}")
    print("wrote", out)
    return all_ok


def write_grid(root: Path = DATA_ROOT, out: Path = RESULTS / "fig_samples.png",
               seed: int = 42) -> None:
    """4x8 grid from TRAIN: rows 1-2 = 16 random REAL, rows 3-4 = 16 random FAKE."""
    set_seed(seed)
    rng = random.Random(seed)  # own generator: the sample does not depend on earlier calls
    items = list_files("train", root)
    real = rng.sample([it for it in items if it[1] == 0], 16)
    fake = rng.sample([it for it in items if it[1] == 1], 16)
    samples = load_items(real + fake, "train")

    fig, axes = plt.subplots(4, 8, figsize=(12, 6.5))
    for ax, (img, label, path) in zip(axes.flat, samples):
        # 'nearest' shows the true 32x32 pixels instead of a smoothed, misleading upscale
        ax.imshow(img, interpolation="nearest")
        ax.set_title("REAL" if label == 0 else "FAKE", fontsize=8,
                     color="tab:blue" if label == 0 else "tab:red")
        ax.axis("off")
    fig.suptitle(f"CIFAKE train split: 16 real (top) vs 16 fake (bottom), seed {seed}")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    ok = write_counts()
    write_grid()
    print("ALL COUNTS MATCH 50k/50k train, 10k/10k test" if ok else "COUNT MISMATCH - investigate before Stage 2")
