# ai-image-detector

Real vs AI-generated image detection on CIFAKE (DIP course project), reproducing Bird & Lotfi, IEEE Access 2024.
Runs in Google Colab; data and weights live in the shared Drive folder `ai-image-detector-shared/`, never in git.

Start every notebook with the cell in `notebooks/00_start.ipynb`.
Label convention: 0 = REAL, 1 = FAKE.

## Split hashes

Created by `python -m src.split` (seed 42, 10% validation, stratified).
Verify with `sha256sum data/splits/*.idx`.

| File | Images | SHA-256 |
|---|---|---|
| data/splits/train.idx | 90000 | `449802414daffea72fef33ef4c4f59fd759dccd7ad3ebde6b1ca97b7c05e11ed` |
| data/splits/val.idx | 10000 | `b378a37add35e24513c7a266a3dd5f55f214ca6ae55c6a253e3c9adf8345f4be` |
| data/splits/test.idx | 20000 | `e98e00e5a7219bd7a92efcdaede16ee71b292198d381dcaea2e6db19e935d87c` |

## Run the demo (Stage 9)

Deliverable: `app.py` (launcher) + `src/demo/app.py` (the app) + this launch procedure. A **CPU runtime is enough**.

1. New Colab notebook → *Runtime → Change runtime type → CPU*. Open `notebooks/00_start.ipynb` and run its first cell
   (mounts Drive, clones the repo, installs the pinned libraries, unzips CIFAKE for the example gallery).
2. Run in a new cell:
   ```
   %cd /content/ai-image-detector
   !python app.py
   ```
   The output prints `models loaded and SHA-256 checked: ...` and then a public `https://....gradio.live` link.
   Open it (any browser, phone included). The cell keeps running while the demo is up; stop it with the Stop button.
   `notebooks/09_demo.ipynb` does the same with all code inline.
3. The public link **expires after 72 hours**: relaunch about one hour before the presentation and share the new link.

What the demo shows: Real / AI-generated from the three frozen Core models (baseline, SVM, CNN reference seed) with
confidence; the image as the models see it (**32 × 32**, the models' input size); its Fourier spectrum; the CNN's Grad-CAM;
the B1 JPEG-quality slider (100 → 30, live); a *Final results* tab read from the official Stage 8A files; and a separate
*Bonus B4 — validation-only experiment* tab. Weights come from Drive `ai-image-detector-shared/weights/` and are refused if
their SHA-256 differs from `results/stage5a_models.json`, `results/cnn_models.json` or `results/bonus_b4/b4_models.json`.
Options: `python app.py --no-share` (local link only), `--no-b4` (skip the bonus model).
