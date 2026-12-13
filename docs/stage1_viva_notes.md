# Stage 1 — what the code does and how to defend it

## 1. Download cell (notebook 01, cell 1.1)
- **Credentials**: read from Colab Secrets with `userdata.get(...)` and put only into the process environment (`KAGGLE_USERNAME`, `KAGGLE_KEY`), which the Kaggle CLI reads. They are never typed in a cell, printed, or committed.
- **"Once"**: if `data/cifake.zip` already exists in the shared Drive folder, the download is skipped. Drive is the permanent copy; Colab's `/content` disk is wiped on disconnect.
- **Why unzip to `/content` instead of reading from Drive**: Drive is a network filesystem; opening 120k tiny files over it is very slow. One ~100 MB zip copied and unzipped locally takes seconds.
- **SHA-256 of the zip**: a fingerprint of the exact data version. If Kaggle ever updates the dataset, a different hash shows it. Logged in IMPLEMENTATION_LOG.md.

## 2. `src/data.py`
- **Label convention**: 0 = REAL, 1 = FAKE, fixed in one dict (`CLASSES`) used by every stage.
- **Folder discovery, not assumption**: `find_split_dir` matches `train`/`test` case-insensitively up to two levels deep and *raises an error* if it finds zero or several. Failing loudly beats silently loading the wrong folder.
- **Sorted file lists**: `os.listdir` order differs between machines. Stage 2 saves split indices into this list, so the list order must be identical for both members → `sorted(...)`.
- **Lazy loading** (`iter_split` is a generator): 100k images × 32×32×3 bytes ≈ 300 MB as uint8 (much more as float). Yielding one at a time keeps memory flat.
- **`convert("RGB")`**: guarantees shape (32, 32, 3) even if a file were grayscale or had an alpha channel.
- **Test lock**: `list_files`/`count_files` only read directory entries, so counting test files is allowed. Opening test pixels raises `PermissionError` unless `allow_test=True`, which only Stage 8A will pass. This turns the guide's "test is touched once" rule into code, not just discipline.

## 3. `src/data_stats.py`
- Counts come from file names only (`count_files`), so `data_stats.csv` covers test without opening a test image.
- Expected 50k/50k train and 10k/10k test (paper). A `match` column makes the check explicit.
- Grid: 16 REAL + 16 FAKE drawn with a seeded `random.Random(42)` from **train**. `interpolation="nearest"` shows real 32×32 pixels; smooth upscaling would hide exactly the pixel-level artefacts this project studies.

## 4. `src/format_check.py` — the most important viva point of Stage 1
- **Why**: if REAL and FAKE files were saved differently (format, JPEG quality, chroma subsampling), a classifier can score high by learning the *compression*, not the *generator*. This is called **shortcut learning**. Stage 6 (JPEG robustness) is where we test whether our detectors depend on it.
- **How JPEG quality is estimated**: a JPEG file stores the 8×8 quantisation tables the encoder used. The common IJG encoder (Pillow, OpenCV, libjpeg) builds them by scaling one standard table:
  `scale = 5000/Q` if Q < 50 else `200 − 2Q`; `table = clip((std × scale + 50) // 100, 1, 255)`.
  We compute this table for Q = 1…100 and choose the Q closest to the file's luminance table. We compare **sorted** values so the result does not depend on table ordering (zig-zag vs row order). `quality_exact=True` means a perfect match, i.e. the file was very likely written by an IJG-style encoder at exactly that quality; `False` means a non-standard table and the estimate is approximate.
- **Subsampling** (4:4:4 / 4:2:0): how much colour resolution the encoder discarded. A class difference here is also a possible shortcut.
- **File size alone is not evidence**: smooth images compress better than textured ones, so a size gap can come from content. Format, quality and subsampling are the real "how was it saved" signals.
- Tested: `tests/test_data.py` saves JPEGs at Q = 50, 75, 90, 95 and checks the estimator recovers each exactly.

## Likely viva questions
1. *Why not open test images now just to look?* Any look can influence decisions (preprocessing, thresholds), which leaks test information and biases the final numbers. The code blocks it.
2. *Why seed the grid sample?* Same figure for every run and every member; reproducibility.
3. *What would you do if the classes differ in JPEG quality?* Record it now; in Stage 6 re-compress all images to the same quality and measure how much accuracy drops. A big drop means the detector relied on compression.
4. *Why 100 files per class, not all?* It is a format check, not a statistic: if every one of 100 random files shares the same settings, a systematic class difference would almost certainly have shown up. (If the result is mixed, re-run with a larger `n_per_class`.)
