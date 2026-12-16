"""Bonus B3: cross-generator test on EXTERNAL images (bonus experiment; the CIFAKE test set is not used).

Question: our detectors were trained on CIFAKE, whose fakes all come from Stable Diffusion 1.4. Do they
still recognise images from OTHER generators? (Corvi et al., ICASSP 2023: detectors trained on one
generator often fail on others.) And are the frequency traces we found in Stage 4 generator-specific?

Data: Tiny-GenImage (Hugging Face TheKernel01/Tiny-GenImage, a small version of GenImage,
Zhu et al., NeurIPS 2023; licence CC BY-NC-SA 4.0), its VALIDATION part, pinned to one revision.
  generator id -> name (dataset card order, checked on the file names in the run log):
  0 real (ImageNet photos), 1 ADM, 2 BigGAN, 3 GLIDE, 4 Midjourney, 5 SD 1.4, 6 SD 1.5, 7 VQDM, 8 Wukong.
  SD 1.4 / SD 1.5 = the "same family as CIFAKE" control; the other 6 = the real cross-generator test.

Slice: 250 images per generator (2,000 fakes) + 500 real = 2,500 planned; 2,250 in the run because SD 1.4 is absent, drawn with a fixed seed.
  The validation part turned out to contain NO SD 1.4 images (Hana's run: real 3,500, 500 per other
  generator, SD 1.4 = 0). Generators with too few validation images are therefore filled from the TRAIN
  part (read file by file, only that generator's rows, stopping as soon as there are enough). We train
  nothing, so Tiny-GenImage's train images are as unseen by our models as its validation images.
  RESULT of that search (2026-12-16): SD 1.4 is in NO file of the dataset (0 of 7,000 + 28,000 rows), so it
  is left out and reported; SD 1.5 (fine-tuned from SD 1.4, same decoder) is the CIFAKE-family control.

Into CIFAKE's format (every image, real and fake, through the SAME steps):
  decode -> RGB -> centre crop to a square -> resize to 32x32 (area averaging, PIL BOX)
  -> JPEG quality 75 with 4:2:0 chroma subsampling (Stage 1.5: every CIFAKE image is JPEG Q75 4:2:0).
  The JPEG step matters: GenImage's real photos are JPEG files and many fakes are PNG, a known format
  shortcut (a detector could spot "was this ever a JPEG"). After 32x32 + one common Q75 encoding both
  classes have the same format history at the size our models see. The original format of every image
  is still recorded (b3_slice.csv) so the report can state the caveat.

Models: the FROZEN Core models only (baseline, SVM, CNN seeds 0-2), loaded with their recorded SHA-256.
Nothing is retrained.

Writes:
  Drive external/bonus_b3/tiny_genimage_b3_32px.npz  the 2,250 converted images + labels + generator ids
                                                     (+ its SHA-256 in results/bonus_b3/b3_manifest.json)
  results/bonus_b3/  b3_manifest.json   source revision, parquet SHA-256, seed, counts, slice hash
                     b3_slice.csv       per image: source file + row, original path/format/size, generator
                     b3_results.csv     per model x generator: n, accuracy at 0.5, mean P(fake), AUC vs real
                     b3_frequency.csv   per generator x FFT ring: Cohen's d vs the B3 real images
                                        (+ the CIFAKE training d from results/frequency_stats.csv)
                     b3_summary.md      THE per-generator table
                     fig_b3_detection.png   detection rate per generator and model
                     fig_b3_radial_d.png    Cohen's d per FFT ring, one panel per generator, CIFAKE as reference
                     b3_findings.md     (written by hand after the run: the paragraph the guide asks for)

Run from the repo root (CPU is fine; ~10 min: 1.7 GB download + features):
    python -m src.bonus.b3_cross_generator
"""
import csv
import hashlib
import io
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.analysis.frequency import cohens_d
from src.eval.metrics import compute_metrics, write_rows
from src.features.fft import N_BINS, fft_features
from src.models.cnn import load_cnn_detector
from src.models.common import sha256_of
from src.models.train import SHARED_DIR, WEIGHTS_DIR, load_detectors
from src.preprocess import preprocess
from src.train import RESULTS, SEEDS

REPO_ID = "TheKernel01/Tiny-GenImage"
REVISION = "89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69"         # pinned (Hana's discovery run, 2026-12-16)
FILES = [f"data/validation-0000{i}-of-00004.parquet" for i in range(4)]
TRAIN_FILES = [f"data/train-{i:05d}-of-00014.parquet" for i in range(14)]   # only for generators missing from validation
GENERATORS = {0: "real", 1: "adm", 2: "biggan", 3: "glide", 4: "midjourney", 5: "sd14", 6: "sd15",
              7: "vqdm", 8: "wukong"}
LABEL_NAMES = {"real": "Real (ImageNet)", "adm": "ADM", "biggan": "BigGAN", "glide": "GLIDE",
               "midjourney": "Midjourney", "sd14": "SD 1.4", "sd15": "SD 1.5", "vqdm": "VQDM", "wukong": "Wukong"}
N_PER_GENERATOR, N_REAL = 250, 500
SAMPLE_SEED = 3
CIFAKE_JPEG_QUALITY = 75
B3_DIR = "bonus_b3"
B3_RESULTS = RESULTS / B3_DIR
B3_DRIVE = SHARED_DIR / "external" / B3_DIR
SLICE_FILE = "tiny_genimage_b3_32px.npz"
B3_TITLE = "Bonus B3 — cross-generator test on external data (Tiny-GenImage; CIFAKE test set not used)"


# ---------------- data: download, select, convert ----------------

def download_one(name: str, revision: str = REVISION) -> Path:
    from huggingface_hub import hf_hub_download            # only needed for the real run
    return Path(hf_hub_download(REPO_ID, name, repo_type="dataset", revision=revision))


def download(revision: str = REVISION):
    """The 4 validation parquet files (pinned revision) -> local paths + their SHA-256."""
    paths = [download_one(f, revision) for f in FILES]
    return paths, {f: sha256_of(p) for f, p in zip(FILES, paths)}


def read_meta(paths, first_index: int = 0, keep=None):
    """One record per row of every file: file index, row, label, generator, original path. Bytes are
    dropped right away, so only one file's images are in memory at a time. keep: generator ids to keep
    (None = all)."""
    import pyarrow.parquet as pq
    meta = []
    for fi, p in enumerate(paths, start=first_index):
        t = pq.read_table(p, columns=["label", "generator", "image"])
        labels, gens = t.column("label").to_pylist(), t.column("generator").to_pylist()
        img_paths = [im.get("path") or "" for im in t.column("image").to_pylist()]
        meta += [{"file": fi, "row": r, "label": int(l), "generator": int(g), "orig_path": ip}
                 for r, (l, g, ip) in enumerate(zip(labels, gens, img_paths)) if keep is None or int(g) in keep]
        del t
    return meta


def missing_generators(meta, n_per_generator: int = None, n_real: int = None):
    n_per_generator = N_PER_GENERATOR if n_per_generator is None else n_per_generator
    n_real = N_REAL if n_real is None else n_real
    have = {k: sum(m["generator"] == k for m in meta) for k in GENERATORS}
    return {k for k, c in have.items() if c < (n_real if k == 0 else n_per_generator)}


def fill_from_train(meta, paths, file_names, train_source):
    """Discovery found that the validation part has NO SD 1.4 images. For every generator with too few
    validation images, read TRAIN files one at a time (keeping ONLY that generator's rows) until there are
    enough. Nothing is trained, so using train images of Tiny-GenImage is fine; the other generators stay
    validation-only. train_source = list of (name, path-or-callable). Returns the generators still missing."""
    need = missing_generators(meta)
    for name, src in train_source:
        if not need:
            break
        p = src() if callable(src) else Path(src)
        extra = read_meta([p], first_index=len(paths), keep=need)
        paths.append(p)
        file_names.append(name)
        meta += extra
        print(f"  {name}: +{len(extra)} images of {sorted(GENERATORS[k] for k in need)}", flush=True)
        need = missing_generators(meta)
    return need


def check_labels(meta) -> None:
    """generator 0 <=> label 0 (real), every other generator <=> label 1; unknown ids refused."""
    for m in meta:
        if m["generator"] not in GENERATORS:
            raise ValueError(f"unknown generator id {m['generator']}")
        if (m["generator"] == 0) != (m["label"] == 0):
            raise ValueError(f"label {m['label']} does not match generator {m['generator']}")


def select_sample(meta, n_per_generator: int = None, n_real: int = None, seed: int = SAMPLE_SEED, skip=()):
    """Fixed-seed sample: n_real real images + n_per_generator per fake generator. Returns the chosen
    meta records in (generator, file, row) order, so the same seed gives the same slice everywhere."""
    n_per_generator = N_PER_GENERATOR if n_per_generator is None else n_per_generator
    n_real = N_REAL if n_real is None else n_real
    check_labels(meta)
    rng = np.random.default_rng(seed)
    chosen = []
    for g in sorted(GENERATORS):
        if g in skip:
            continue
        rows = sorted((m for m in meta if m["generator"] == g), key=lambda m: (m["file"], m["row"]))
        n = n_real if g == 0 else n_per_generator
        if len(rows) < n:
            raise ValueError(f"generator {GENERATORS[g]}: only {len(rows)} images, need {n}")
        pick = np.sort(rng.choice(len(rows), size=n, replace=False))
        chosen += [rows[i] for i in pick]
    return chosen


def to_cifake_format(data: bytes, size: int = 32, quality: int = CIFAKE_JPEG_QUALITY) -> np.ndarray:
    """Original image bytes -> uint8 (32, 32, 3) in CIFAKE's format: RGB, centre square crop,
    area-averaged down-sampling (PIL BOX), then JPEG Q75 4:2:0 encode + decode."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s)).resize((size, size), Image.BOX)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=2)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def original_info(data: bytes):
    with Image.open(io.BytesIO(data)) as im:
        return im.format or "?", im.size[0], im.size[1]


def build_slice(paths, chosen):
    """Convert the chosen images (one parquet file at a time) -> images, labels, generators, records."""
    import pyarrow.parquet as pq
    X = np.empty((len(chosen), 32, 32, 3), dtype=np.uint8)
    records = [dict(m) for m in chosen]
    by_file = {}
    for i, m in enumerate(chosen):
        by_file.setdefault(m["file"], []).append(i)
    for fi, idxs in sorted(by_file.items()):
        col = pq.read_table(paths[fi], columns=["image"]).column("image")
        for i in idxs:
            data = col[records[i]["row"]].as_py()["bytes"]
            fmt, w, h = original_info(data)
            records[i].update(orig_format=fmt, orig_width=w, orig_height=h)
            X[i] = to_cifake_format(data)
        del col
    y = np.array([m["label"] for m in records], dtype=np.int64)
    g = np.array([m["generator"] for m in records], dtype=np.int64)
    return X, y, g, records


def slice_hash(X: np.ndarray, y: np.ndarray, g: np.ndarray) -> str:
    """Content hash of the converted slice (independent of how the npz file is compressed)."""
    h = hashlib.sha256()
    for a in (X, y, g):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def save_slice(path: Path, X, y, g) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, images=X, labels=y, generators=g)
    return slice_hash(X, y, g)


def load_slice(path: Path, expected_hash: str = None):
    with np.load(path) as z:
        X, y, g = z["images"], z["labels"], z["generators"]
    if expected_hash is not None and slice_hash(X, y, g) != expected_hash:
        raise ValueError(f"{Path(path).name}: content hash differs from the recorded one")
    return X, y, g


# ---------------- evaluation of the frozen Core models ----------------

def per_generator_rows(model: str, p: np.ndarray, y: np.ndarray, g: np.ndarray, threshold: float = 0.5):
    """For each generator: n, accuracy at the threshold (fakes: share called FAKE = detection rate;
    real: share called REAL), mean P(fake), and for fakes the AUC against the B3 real images
    (threshold-free: can the model still RANK this generator's fakes above real photos?).
    Plus one 'all' row = every image, shared metrics."""
    rows = []
    real = g == 0
    for gid, name in GENERATORS.items():
        sel = g == gid
        if not sel.any():
            continue
        correct = (p[sel] >= threshold) == (y[sel] == 1)
        auc = float("nan")
        if gid != 0:
            both = sel | real
            auc = compute_metrics(y[both], p[both], threshold)["roc_auc"]
        rows.append({"model": model, "generator": name, "n": int(sel.sum()), "accuracy": float(correct.mean()),
                     "mean_p_fake": float(p[sel].mean()), "auc_vs_real": auc})
    m = compute_metrics(y, p, threshold)
    rows.append({"model": model, "generator": "all", "n": len(y), "accuracy": m["accuracy"],
                 "mean_p_fake": float(p.mean()), "auc_vs_real": m["roc_auc"]})
    return rows


def cnn_mean_rows(rows, seed_models):
    """cnn_mean / cnn_std rows over the CNN seeds, per generator."""
    out = []
    gens = list(dict.fromkeys(r["generator"] for r in rows))
    for gen in gens:
        rs = [r for r in rows if r["model"] in seed_models and r["generator"] == gen]
        for stat, fn in (("mean", np.mean), ("std", lambda v: np.std(v, ddof=1) if len(v) > 1 else 0.0)):
            out.append({"model": f"cnn_{stat}", "generator": gen, "n": rs[0]["n"],
                        **{k: float(fn([r[k] for r in rs])) for k in ("accuracy", "mean_p_fake", "auc_vs_real")}})
    return out


def b3_summary_markdown(rows, n_total: int) -> str:
    get = {(r["model"], r["generator"]): r for r in rows}
    models = [("baseline_logreg_pixels", "Baseline"), ("svm_rbf_dip_features", "SVM"), ("cnn_mean", "CNN (3 seeds)")]
    lines = [f"## {B3_TITLE}", "",
             f"{n_total:,} external images (Tiny-GenImage validation part, converted to 32x32 JPEG Q75 like CIFAKE). "
             "Frozen Core models, threshold 0.5. CIFAKE's fakes come from SD 1.4 only.", "",
             "**Accuracy (%)**: for a generator = share of its fakes called FAKE (detection rate); for real = share "
             "called REAL. **AUC** = this generator's fakes vs the real images (0.5 = cannot tell them apart).", "",
             "| generator | n | " + " | ".join(f"{n} acc" for _, n in models) + " | " +
             " | ".join(f"{n} AUC" for _, n in models) + " |",
             "|" + "---|" * (2 + 2 * len(models))]
    for gname in list(GENERATORS.values()) + ["all"]:
        if (models[0][0], gname) not in get:
            continue
        acc, auc = [], []
        for m, _ in models:
            r = get[(m, gname)]
            sd = get.get(("cnn_std", gname)) if m == "cnn_mean" else None
            acc.append(f"{100 * r['accuracy']:.1f}" + (f" ± {100 * sd['accuracy']:.1f}" if sd else ""))
            auc.append("-" if np.isnan(r["auc_vs_real"]) else f"{r['auc_vs_real']:.3f}")
        label = LABEL_NAMES.get(gname, "all images")
        lines.append(f"| {label} | {get[(models[0][0], gname)]['n']} | " + " | ".join(acc) + " | " + " | ".join(auc) + " |")
    return "\n".join(lines) + "\n"


# ---------------- frequency traces per generator ----------------

def radial_profiles(X: np.ndarray) -> np.ndarray:
    """(N, 16) radial log-spectrum profiles, the exact Stage 3/4 computation."""
    return np.stack([fft_features(preprocess(im)) for im in X])


def frequency_rows(profiles: np.ndarray, g: np.ndarray, cifake_stats: Path = RESULTS / "frequency_stats.csv"):
    """Cohen's d per FFT ring: each generator's fakes vs the B3 real images (+ CIFAKE's train d)."""
    cifake = {}
    if Path(cifake_stats).exists():
        with open(cifake_stats, newline="") as f:
            cifake = {int(r["ring_k"]): float(r["cohens_d"]) for r in csv.DictReader(f) if r["signal"] == "image"}
    real = profiles[g == 0]
    rows = []
    for gid, name in GENERATORS.items():
        if gid == 0 or not (g == gid).any():
            continue
        d = cohens_d(real, profiles[g == gid])
        rows += [{"generator": name, "ring_k": k, "cohens_d": float(d[k]),
                  "cifake_train_d": cifake.get(k, float("nan"))} for k in range(N_BINS)]
    return rows


def plot_radial_d(freq_rows, out: Path) -> None:
    gens = list(dict.fromkeys(r["generator"] for r in freq_rows))
    ncol = 4
    nrow = int(np.ceil(len(gens) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 3.4 * nrow), sharex=True, sharey=True, squeeze=False)
    ks = np.arange(1, N_BINS)                                # ring 0 (DC = mean brightness) left out, as in Stage 4
    for ax, gen in zip(axes.flat, gens):
        rs = {r["ring_k"]: r for r in freq_rows if r["generator"] == gen}
        ax.axhline(0, color="#999999", linewidth=1)
        ax.plot(ks, [rs[k]["cifake_train_d"] for k in ks], color="#888888", linestyle="--", linewidth=1.5,
                label="CIFAKE (SD 1.4 vs CIFAR)")
        ax.plot(ks, [rs[k]["cohens_d"] for k in ks], color="#6a4ce2", linewidth=2.2, marker="o", markersize=4,
                label="this generator vs ImageNet real")
        ax.set_title(LABEL_NAMES.get(gen, gen), fontsize=13)
        ax.grid(color="#eeeeee")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(gens):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("FFT ring k (low → high frequency)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cohen's d (fake − real)")
    axes.flat[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Bonus B3 — are the frequency traces generator-specific? (positive d = more energy in the fakes)",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_detection(rows, out: Path) -> None:
    get = {(r["model"], r["generator"]): r for r in rows}
    gens = [g for g in GENERATORS.values() if ("svm_rbf_dip_features", g) in get]
    models = [("baseline_logreg_pixels", "#f47230", "Baseline (pixels)"), ("svm_rbf_dip_features", "#257de0", "SVM (DIP features)"),
              ("cnn_mean", "#00b894", "CNN (mean of 3 seeds)")]
    x = np.arange(len(gens))
    w = 0.26
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i, (m, colour, label) in enumerate(models):
        ys = [100 * get[(m, g)]["accuracy"] for g in gens]
        err = [100 * get[("cnn_std", g)]["accuracy"] for g in gens] if m == "cnn_mean" else None
        ax.bar(x + (i - 1) * w, ys, w - 0.03, color=colour, label=label, yerr=err, capsize=3,
               error_kw={"elinewidth": 1})
    ax.axhline(50, color="#999999", linestyle="--", linewidth=1)
    ax.set_xticks(x, [LABEL_NAMES[g] for g in gens], rotation=20, ha="right", rotation_mode="anchor")
    ax.set_ylabel("accuracy (%)\n(fakes: called FAKE; real: called REAL)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#eeeeee")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Bonus B3 — detection per generator (external data, frozen Core models)", pad=30)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------- the B3 run ----------------

def main(results_dir: Path = B3_RESULTS, drive_dir: Path = B3_DRIVE, weights_dir: Path = WEIGHTS_DIR,
         core_results: Path = RESULTS, paths=None, train_paths=None):
    """paths: the validation parquet files, train_paths: train files for generators missing from validation
    (None = download the pinned revision)."""
    results_dir, drive_dir = Path(results_dir), Path(drive_dir)
    if results_dir.name != B3_DIR or drive_dir.name != B3_DIR:
        raise PermissionError(f"B3 writes only into '{B3_DIR}' folders")
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = results_dir / "b3_manifest.json"
    slice_path = drive_dir / SLICE_FILE

    if slice_path.exists() and manifest_path.exists():           # re-run: reuse the frozen slice
        manifest = json.loads(manifest_path.read_text())
        X, y, g = load_slice(slice_path, manifest["slice_sha256"])
        print(f"reusing the B3 slice {slice_path} (content hash OK)")
    else:
        t0 = time.time()
        if paths is None:
            paths, _ = download()
            names = list(FILES)
            train_source = [(f, (lambda f=f: download_one(f))) for f in TRAIN_FILES]
        else:
            paths, names = list(paths), [Path(p).name for p in paths]
            train_source = [(Path(p).name, p) for p in (train_paths or [])]
        print(f"source: {REPO_ID} @ {REVISION[:12]}, {len(paths)} validation files ({time.time() - t0:.0f} s)", flush=True)
        meta = read_meta(paths)
        counts = {GENERATORS[k]: sum(m["generator"] == k for m in meta) for k in GENERATORS}
        print("images per generator in the validation part:", counts)
        n_val_files = len(paths)
        still_missing = fill_from_train(meta, paths, names, train_source) if missing_generators(meta) else set()
        if still_missing:
            print("WARNING: not enough images, generator left out:", sorted(GENERATORS[k] for k in still_missing))
        file_hashes = {n: sha256_of(p) for n, p in zip(names, paths)}
        chosen = select_sample(meta, skip=still_missing)
        X, y, g, records = build_slice(paths, chosen)
        h = save_slice(slice_path, X, y, g)
        write_rows(results_dir / "b3_slice.csv",
                   [{"i": i, "generator": GENERATORS[r["generator"]], "label": r["label"], "source_file": names[r["file"]], "source_row": r["row"],
                     "orig_path": r["orig_path"], "orig_format": r["orig_format"], "orig_width": r["orig_width"],
                     "orig_height": r["orig_height"]} for i, r in enumerate(records)], replace_all=True)
        fmt = {}
        for r in records:
            fmt.setdefault(GENERATORS[r["generator"]], {}).setdefault(r["orig_format"], 0)
            fmt[GENERATORS[r["generator"]]][r["orig_format"]] += 1
        manifest = {"experiment": B3_TITLE, "source": REPO_ID, "revision": REVISION, "files_sha256": file_hashes,
                    "generators": GENERATORS, "available_per_generator_validation": counts,
                    "from_train_part": sorted({GENERATORS[r["generator"]] for r in records if r["file"] >= n_val_files}),
                    "generators_left_out": sorted(GENERATORS[k] for k in still_missing), "sample_seed": SAMPLE_SEED,
                    "n_per_generator": N_PER_GENERATOR, "n_real": N_REAL,
                    "conversion": "RGB, centre square crop, PIL BOX resize to 32x32, JPEG Q75 4:2:0 (like CIFAKE)",
                    "original_formats": fmt, "slice_file": f"Drive external/{B3_DIR}/{SLICE_FILE}",
                    "slice_sha256": h, "cifake_test_set_used": False}
        manifest_path.write_text(json.dumps(manifest, indent=1))
        print("original file formats per generator:", fmt)
        print("example original paths:", {GENERATORS[k]: next(r["orig_path"] for r in records if r["generator"] == k)
                                          for k in GENERATORS if k not in still_missing})
        print(f"slice: {len(y)} images -> {slice_path} (content SHA-256 {h[:12]}...)", flush=True)

    # ---- the frozen Core models (SHA-256 checked when loading) ----
    base, svm = load_detectors(weights_dir, core_results)
    cnns = [load_cnn_detector(weights_dir, core_results, seed=s) for s in SEEDS]
    rows = []
    for det in [base, svm] + cnns:
        t0 = time.time()
        p = np.asarray(det.predict_proba(X), dtype=np.float64)
        rows += per_generator_rows(det.name, p, y, g)
        print(f"  {det.name:24s} all-image accuracy {rows[-1]['accuracy']:.4f}  ({time.time() - t0:.0f} s)", flush=True)
    rows += cnn_mean_rows(rows, [d.name for d in cnns])
    write_rows(results_dir / "b3_results.csv", rows, replace_all=True)
    md = b3_summary_markdown(rows, len(y))
    (results_dir / "b3_summary.md").write_text(md)
    plot_detection(rows, results_dir / "fig_b3_detection.png")

    freq = frequency_rows(radial_profiles(X), g, Path(core_results) / "frequency_stats.csv")
    write_rows(results_dir / "b3_frequency.csv", freq, replace_all=True)
    plot_radial_d(freq, results_dir / "fig_b3_radial_d.png")
    print("\n" + md)
    print("Cohen's d per generator, mean over the top band (rings 13-15; CIFAKE train: "
          f"{np.mean([r['cifake_train_d'] for r in freq if r['ring_k'] >= 13 and r['generator'] == freq[0]['generator']]):+.2f}):")
    for gen in dict.fromkeys(r["generator"] for r in freq):
        print(f"  {LABEL_NAMES[gen]:12s} {np.mean([r['cohens_d'] for r in freq if r['generator'] == gen and r['ring_k'] >= 13]):+.2f}")
    print("wrote", results_dir, "and", slice_path)
    return rows, freq


if __name__ == "__main__":
    main()
