# Stage 3 — preprocessing and feature extraction: what the code does and how to defend it

## What exists
- `src/preprocess.py` — grayscale + float normalisation, each a flag.
- `src/features/fft.py`, `residual.py`, `texture.py` — the three feature families.
- `src/features/build.py` — stacks them into a 23-value vector, caches train/val to Drive, refuses test.
- `tests/test_features.py` — 12 tests (sine peak, constant residual, test refusal, …).
- Drive `cache/features/`: train (90000, 23), val (10000, 23) + labels + meta; **no test cache**.

## 1. Preprocessing (3.1)
- Grayscale with ITU-R BT.601 weights: Y = 0.299 R + 0.587 G + 0.114 B — the luminance JPEG itself uses. Decided in D2: FFT features on grayscale keeps the 16-bin vector simple and comparable.
- Our loader returns **RGB** (Pillow); OpenCV's default is BGR. Using the wrong constant would weight blue as if it were red. A test checks that pure red/green/blue map to 76/150/29.
- Normalisation uint8 → float32 in [0, 1] so all features have the same scale whatever the storage type.
- Both are flags so an ablation can switch them off.

## 2. Fourier spectrum (3.2–3.3) — `fft.py`
- 2-D FFT: decomposes the image into 2-D sinusoids; |F(u,v)| says how much of frequency (u,v) the image contains.
- **fftshift** moves the zero frequency (DC = mean brightness) from the corner to the centre. Then distance from the centre = frequency. Without it the radial average mixes unrelated frequencies (guide's "careful of").
- **log(1 + |F|)**: magnitudes span several orders of magnitude and DC dominates; the log compresses the range so mid/high frequencies are visible. "+1" avoids log(0) (guide's "avoid").
- **Radial (azimuthal) average**: average the spectrum over rings of radius k = 0…15. Result: one 16-value profile from low to high frequency. Averaging over the angle removes orientation, which depends on image content (e.g. a horizontal horizon), not on the generator.
- A 32×32 image has frequencies up to 16 cycles/image (Nyquist). Rings with radius ≥ 16 exist only in the corners (incomplete circles), so they are left out. Limitation to state: only 16 bins → coarse frequency resolution.
- Test: a sine with k cycles per image must peak at ±k from the centre and in ring k (checked for k = 2, 4, 8, 12), and a horizontal and vertical sine give the same radial profile.

## 3. Noise residual (3.4) — `residual.py`
- residual = image − 3×3 median-filtered image. The median removes isolated pixel-level fluctuations but keeps edges and flat areas, so the residual is mostly fine "noise": sensor/demosaicing noise for camera photos, generator/up-sampling artefacts for synthetic images.
- Summarised by mean, variance and **kurtosis** (Fisher: a normal distribution has 0; heavy tails = a few strong outliers → large kurtosis). For a perfectly flat residual kurtosis is 0/0, so we return 0.
- Border mode 'reflect' mirrors the image edge instead of padding with zeros, which would create fake edges.
- Tests: a constant image has zero residual; a single bright pixel survives exactly in the residual.

## 4. GLCM texture (3.5) — `texture.py`
- Grey-Level Co-occurrence Matrix: counts how often grey level i is next to grey level j (distance 1, directions 0°, 45°, 90°, 135°). From it: **contrast** (neighbours differ), **homogeneity** (neighbours similar), **energy** (few dominant pairs = uniform texture), **correlation** (neighbour predictability).
- **Quantised to 32 grey levels**: a 32×32 image gives only ~1,000 pixel pairs per direction — far too few to fill a 256×256 matrix meaningfully; 32 levels give stable statistics. A design decision to state.
- Averaged over the 4 directions → orientation-independent.

## 5. Feature vector and cache (3.6) — `build.py`
- 23 features = 16 FFT + 3 residual + 4 GLCM, names in `FEATURE_NAMES`.
- Cache: `{split}.npy` (features), `{split}_labels.npy`, `{split}_meta.json` (feature names, N, SHA-256 of the .idx used). `load_cache` refuses a cache built from a different split → no silent mismatch.
- **Refuses split="test"**: test features are computed in memory only, inside the single Stage 8A run, so nobody can explore them earlier.
- No feature scaler is fitted here; Stage 5A fits it on **train only** (fitting on val/test would leak their statistics into the model).
- Build time in Colab CPU: 372 s train + 42 s val.

## 6. First look at the cache (train means, not a model result)
FAKE has higher energy at the highest ring (fft_r15 0.72 vs 0.58), higher residual variance (0.0033 vs 0.0022) and higher GLCM contrast (17.2 vs 12.5) than REAL — the opposite of our first visual impression. Possible reasons (hypotheses for Stage 4): CIFAR-10 photos were downsampled from larger images with smoothing; Stable Diffusion images were generated at high resolution and resized, which can keep sharp detail or add aliasing.

## Likely viva questions
1. *Why hand-crafted features if a CNN exists?* — They are interpretable (we can say *which* frequency differs) and give a classical DIP baseline the paper lacks; the research question compares their JPEG robustness.
2. *Why not use the colour channels?* — Decided D2: grayscale for the main features; per-channel FFT is an optional ablation.
3. *Why median and not Gaussian filter for the residual?* — Gaussian blurs edges, so edges would leak into the residual; median keeps edges and removes impulse-like noise.
4. *What does a large effect at high frequency mean?* — The classes differ in fine detail (edges, texture, noise), which JPEG compression partially removes — the link to our hypothesis.
