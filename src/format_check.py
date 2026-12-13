"""Stage 1.5: were REAL and FAKE files saved the same way?

For 100 random REAL and 100 random FAKE files from the TRAIN split, record:
file extension, container format, colour mode, pixel size, file size in bytes, and
(for JPEG) the estimated quality and chroma subsampling.

Why it matters: if the two classes were compressed differently, a detector can
reach high accuracy by recognising the compression, not the generator (a
"shortcut"). Stage 6 (JPEG robustness) then tests whether ours depends on it.

Run from the repo root:  python -m src.format_check
Outputs: results/format_check.csv (one row per file) and a summary printed for
IMPLEMENTATION_LOG.md.
"""
import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from src.data import DATA_ROOT, list_files

RESULTS = Path(__file__).resolve().parent.parent / "results"

# Standard luminance quantisation table from the JPEG spec (Annex K), which is
# the table the IJG library (used by Pillow and OpenCV) scales for "quality" 1..100.
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,   12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,   14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99])
SAMPLING = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}


def ijg_table(quality: int) -> np.ndarray:
    """The luminance table the IJG encoder writes for a given quality setting."""
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return np.clip((STD_LUMA * scale + 50) // 100, 1, 255)


def estimate_quality(luma_table) -> tuple:
    """Return (best_quality, exact_match) for a file's luminance table.

    We compare SORTED values, so the result does not depend on whether the
    library returns the table in zig-zag or row order. exact_match=False means
    the encoder did not use the standard IJG table (the estimate is then approximate).
    """
    file_sorted = np.sort(np.asarray(luma_table))
    errors = {q: np.abs(np.sort(ijg_table(q)) - file_sorted).sum() for q in range(1, 101)}
    best = min(errors, key=errors.get)
    return best, bool(errors[best] == 0)


def inspect(path: Path, label: int) -> dict:
    row = {"path": str(path), "label": label, "ext": path.suffix.lower(),
           "bytes": path.stat().st_size, "format": None, "mode": None, "size": None,
           "jpeg_quality": None, "quality_exact": None, "subsampling": None}
    with Image.open(path) as im:
        row.update(format=im.format, mode=im.mode, size=f"{im.width}x{im.height}")
        if im.format == "JPEG":
            q, exact = estimate_quality(im.quantization[0])
            row.update(jpeg_quality=q, quality_exact=exact)
            from PIL import JpegImagePlugin
            row["subsampling"] = SAMPLING.get(JpegImagePlugin.get_sampling(im), "other")
    return row


def summarise(rows: list) -> str:
    lines = []
    for label, name in ((0, "REAL"), (1, "FAKE")):
        r = [x for x in rows if x["label"] == label]
        b = np.array([x["bytes"] for x in r])
        q = [x["jpeg_quality"] for x in r if x["jpeg_quality"] is not None]
        lines.append(
            f"{name}: n={len(r)} format={dict(Counter(x['format'] for x in r))} "
            f"size={dict(Counter(x['size'] for x in r))} mode={dict(Counter(x['mode'] for x in r))} "
            f"bytes mean={b.mean():.0f} min={b.min()} max={b.max()} "
            f"jpeg_quality={dict(Counter(q))} exact_table={Counter(x['quality_exact'] for x in r)} "
            f"subsampling={dict(Counter(x['subsampling'] for x in r))}")
    real_fmt = {(x["format"], x["jpeg_quality"], x["subsampling"]) for x in rows if x["label"] == 0}
    fake_fmt = {(x["format"], x["jpeg_quality"], x["subsampling"]) for x in rows if x["label"] == 1}
    same = real_fmt == fake_fmt and len(real_fmt) == 1
    lines.append("VERDICT: both classes share ONE format/quality/subsampling" if same else
                 f"VERDICT: classes DIFFER or are mixed - REAL {sorted(real_fmt, key=str)} vs "
                 f"FAKE {sorted(fake_fmt, key=str)}. Log it; Stage 6 must test this shortcut.")
    return "\n".join(lines)


def main(root: Path = DATA_ROOT, n_per_class: int = 100, seed: int = 42) -> str:
    rng = random.Random(seed)
    items = list_files("train", root)  # TRAIN only, never test
    chosen = (rng.sample([it for it in items if it[1] == 0], n_per_class)
              + rng.sample([it for it in items if it[1] == 1], n_per_class))
    rows = [inspect(p, label) for p, label in chosen]
    out = RESULTS / "format_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows)
    print(summary)
    print("wrote", out)
    return summary


if __name__ == "__main__":
    main()
