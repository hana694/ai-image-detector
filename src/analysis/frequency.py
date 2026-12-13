"""Stage 4: frequency analysis - the visual evidence (TRAIN images only).

From 5,000 real + 5,000 fake training images (fixed seed) this writes:
  results/fig_mean_spectrum.png           4.1 mean log spectrum per class, shared colour scale
  results/fig_spectrum_diff.png           4.2 fake - real, diverging colours centred on 0
  results/fig_radial.png                  4.3 radial profile per class, mean +/- 1 std
  results/fig_residual_mean_spectrum.png  4.4 the same three on the noise residual
  results/fig_residual_spectrum_diff.png
  results/fig_residual_radial.png
  results/frequency_stats.csv             per ring: means, stds, difference, effect size
  results/frequency_findings.md           4.5 DRAFT paragraph with the numbers filled in

Run from the repo root:  python -m src.analysis.frequency
"""
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import load_image
from src.features.fft import N_BINS, log_spectrum, radial_profile
from src.features.residual import noise_residual
from src.preprocess import preprocess
from src.split import load_split

RESULTS = Path(__file__).resolve().parents[2] / "results"
N_PER_CLASS = 5000
SEED = 42
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13})  # slide-readable


def sample_train(n_per_class: int = N_PER_CLASS, seed: int = SEED, root=None):
    """n random REAL and n random FAKE paths from the frozen TRAIN split (never val/test)."""
    items = load_split("train") if root is None else load_split("train", root=root)
    rng = random.Random(seed)
    real = rng.sample([p for p, l in items if l == 0], n_per_class)
    fake = rng.sample([p for p, l in items if l == 1], n_per_class)
    return real, fake


def spectra(paths, use_residual: bool):
    """Stack of centred log spectra (n, 32, 32) and radial profiles (n, 16)."""
    specs, profiles = [], []
    for p in paths:
        gray = preprocess(load_image(p))
        signal = noise_residual(gray) if use_residual else gray
        s = log_spectrum(signal)
        specs.append(s)
        profiles.append(radial_profile(s))
    return np.stack(specs), np.stack(profiles)


def cohens_d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Effect size per column: (mean_b - mean_a) / pooled std. |d| ~0.2 small, ~0.5 medium,
    >=0.8 large (Cohen's rule of thumb). Unlike a raw difference, it accounts for spread,
    so differences at different frequencies can be compared fairly."""
    pooled = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2)
    return (b.mean(0) - a.mean(0)) / pooled


def freq_extent(n: int = 32):
    """imshow extent so the axes read in cycles per image, DC at (0, 0)."""
    return [-n // 2 - 0.5, n // 2 - 0.5, n // 2 - 0.5, -n // 2 - 0.5]


def plot_mean(real_mean, fake_mean, title, out):
    # Colour limits ignore the DC pixel (mean brightness), which is far larger than every
    # other coefficient and would squash all structure into one colour. DC shows saturated.
    c = real_mean.shape[0] // 2
    no_dc = np.ones_like(real_mean, dtype=bool)
    no_dc[c, c] = False
    vmin = min(real_mean[no_dc].min(), fake_mean[no_dc].min())
    vmax = max(real_mean[no_dc].max(), fake_mean[no_dc].max())
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for ax, img, name in zip(axes, (real_mean, fake_mean), ("REAL", "FAKE")):
        im = ax.imshow(img, cmap="viridis", vmin=vmin, vmax=vmax,
                       extent=freq_extent(), interpolation="nearest")
        ax.set_title(f"{name} (n={N_PER_CLASS})")
        ax.set_xlabel("horizontal frequency (cycles/image)")
        ax.set_ylabel("vertical frequency (cycles/image)")
    fig.colorbar(im, ax=axes, label="mean log(1+|F|)  (DC clipped)", shrink=0.85)
    fig.suptitle(title)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_diff(diff, title, out):
    c = diff.shape[0] // 2
    others = np.delete(diff.ravel(), c * diff.shape[1] + c)   # DC excluded from the limits
    v = np.abs(others).max()  # symmetric limits: 0 is always the neutral middle colour
    fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
    im = ax.imshow(diff, cmap="RdBu_r", vmin=-v, vmax=v, extent=freq_extent(), interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("horizontal frequency (cycles/image)")
    ax.set_ylabel("vertical frequency (cycles/image)")
    fig.colorbar(im, ax=ax, label="FAKE - REAL (red = more in FAKE)")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_radial(prof_real, prof_fake, d, title, out):
    # Ring 0 (DC = mean brightness) is left out: it is ~4x larger than the rest, flattens the
    # plot, and is a brightness difference, not a frequency trace. It stays in the CSV.
    k = np.arange(1, N_BINS)
    prof_real, prof_fake, d = prof_real[:, 1:], prof_fake[:, 1:], d[1:]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.3]}, constrained_layout=True)
    for prof, name, color in ((prof_real, "REAL", "tab:blue"), (prof_fake, "FAKE", "tab:red")):
        m, s = prof.mean(0), prof.std(0)
        ax.plot(k, m, "-o", color=color, label=f"{name} mean")
        ax.fill_between(k, m - s, m + s, color=color, alpha=0.2, label=f"{name} ±1 std")
    ax.set_ylabel("mean log(1+|F|) in ring")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    ax2.bar(k, d, color=np.where(d > 0, "tab:red", "tab:blue"))
    ax2.axhline(0, color="black", lw=0.8)
    for t in (-0.8, 0.8):
        ax2.axhline(t, color="gray", ls="--", lw=0.8)
    ax2.set_ylabel("effect size d\n(FAKE vs REAL)")
    ax2.set_xlabel("radial frequency k (cycles/image; 16 = Nyquist)")
    ax2.set_xticks(k)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def analyse(real, fake, use_residual: bool):
    tag = "residual" if use_residual else "image"
    s_r, p_r = spectra(real, use_residual)
    s_f, p_f = spectra(fake, use_residual)
    d = cohens_d(p_r, p_f)
    prefix = "fig_residual_" if use_residual else "fig_"
    what = "noise residual" if use_residual else "grayscale image"
    plot_mean(s_r.mean(0), s_f.mean(0), f"Mean log spectrum of the {what} (train)",
              RESULTS / f"{prefix}mean_spectrum.png")
    plot_diff(s_f.mean(0) - s_r.mean(0), f"Difference FAKE - REAL\n({what}, train)",
              RESULTS / f"{prefix}spectrum_diff.png")
    plot_radial(p_r, p_f, d, f"Radial spectrum profile of the {what} (train, mean ± 1 std)",
                RESULTS / f"{prefix}radial.png")
    rows = [{"signal": tag, "ring_k": k,
             "real_mean": p_r[:, k].mean(), "real_std": p_r[:, k].std(),
             "fake_mean": p_f[:, k].mean(), "fake_std": p_f[:, k].std(),
             "diff_fake_minus_real": p_f[:, k].mean() - p_r[:, k].mean(),
             "cohens_d": d[k]} for k in range(N_BINS)]
    return rows


def band(rows, threshold=0.8):
    """Rings k >= 1 with |d| >= threshold, grouped into runs, e.g. 'k = 3-5, 9-15'."""
    ks = [r["ring_k"] for r in rows[1:] if abs(r["cohens_d"]) >= threshold]   # k >= 1
    if not ks:
        return "none"
    runs, start = [], ks[0]          # group into runs like 3-5, 9-15 (gaps are not hidden)
    for a, b in zip(ks, ks[1:] + [None]):
        if b != a + 1:
            runs.append(f"{start}-{a}" if a != start else f"{a}")
            start = b
    return "k = " + ", ".join(runs)


def write_findings(rows_img, rows_res, out):
    def top(rows):  # DC (k = 0) is brightness, not frequency content: excluded
        return max(rows[1:], key=lambda r: abs(r["cohens_d"]))
    ti, tr = top(rows_img), top(rows_res)
    lowest = min(rows_img[1:], key=lambda r: abs(r["cohens_d"]))
    text = f"""# Frequency findings (Stage 4, train split only)

DRAFT generated by `python -m src.analysis.frequency` from {N_PER_CLASS} REAL + {N_PER_CLASS} FAKE
training images (seed {SEED}). The numbers are computed; the interpretation sentences
must be checked against the figures and rewritten in your own words before committing.

**Numbers.** On the grayscale image, the largest REAL/FAKE difference is in ring
k = {ti['ring_k']} (cycles per image; 16 = Nyquist): FAKE {ti['fake_mean']:.3f} vs REAL {ti['real_mean']:.3f}
mean log-magnitude, effect size d = {ti['cohens_d']:+.2f}. Rings with a large effect
(|d| >= 0.8): {band(rows_img)}. The smallest difference (excluding DC) is at k = {lowest['ring_k']}
(d = {lowest['cohens_d']:+.2f}). On the noise residual, the largest difference is at
k = {tr['ring_k']} (d = {tr['cohens_d']:+.2f}); large-effect rings: {band(rows_res)}.
Positive d = more energy in FAKE.

**Paragraph (draft - verify with the plots):** Real and fake CIFAKE images differ most
in the [low / mid / high] frequency band ({band(rows_img)}), where fake images carry
[more / less] spectral energy than real ones (largest effect d = {ti['cohens_d']:+.2f} at
k = {ti['ring_k']}). [Describe the difference map: is the difference spread evenly over
all directions (a ring) or concentrated on the axes / at specific points such as
multiples of 4 cycles/image, the 8x8 JPEG block grid?] The noise residual shows
[the same / a different] pattern. Possible explanations to discuss: CIFAR-10 photos
were downsampled from larger images with smoothing, while the Stable Diffusion images
were generated at high resolution and resized to 32x32; both classes share the same
JPEG Q75 encoding (Stage 1.5), so the JPEG grid alone cannot explain a class difference.
Limit: 32x32 images give only 16 radial bins, so the frequency resolution is coarse.
"""
    out.write_text(text, encoding="utf-8")


def main(root=None):
    RESULTS.mkdir(parents=True, exist_ok=True)
    real, fake = sample_train(root=root)
    rows_img = analyse(real, fake, use_residual=False)
    rows_res = analyse(real, fake, use_residual=True)
    with open(RESULTS / "frequency_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_img[0]))
        w.writeheader()
        for r in rows_img + rows_res:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
    write_findings(rows_img, rows_res, RESULTS / "frequency_findings.md")
    for rows, name in ((rows_img, "image"), (rows_res, "residual")):
        print(f"{name:8s} ring:", " ".join(f"{r['ring_k']:>5d}" for r in rows))
        print(f"{name:8s} d   :", " ".join(f"{r['cohens_d']:+5.2f}" for r in rows))
    print("wrote 6 figures, frequency_stats.csv and a DRAFT frequency_findings.md to", RESULTS)


if __name__ == "__main__":
    main()
