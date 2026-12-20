# Stage 9 — The demo: what the code does and how to defend it

## What exists
- `app.py` (repository root): the launcher. `python app.py` starts the demo with a public link; `--no-share` keeps it local; `--no-b4` skips the bonus model.
- `src/demo/app.py`: the whole app. It has three parts: input handling, the analysis, and the Gradio interface.
- `tests/test_demo.py` (13 tests): input handling, B1 recompression, the results tab, the examples and the full pipeline. The pipeline test uses stand-in models, so it needs no Drive or weights.
- `notebooks/09_demo.ipynb` (all code inline) and a Stage 9 section in `full_project.ipynb`.
- README section "Run the demo": the launch procedure from a fresh CPU runtime.

## 1. What a visitor sees
1. **Upload any image.** The page shows the image *as the models see it*: 32 × 32 pixels, enlarged 8× with every pixel kept as a visible square.
2. **Three Core answers.** Baseline (pixels), SVM (DIP features) and the CNN reference seed. Each gives a verdict (Real / AI-generated), a confidence and P(AI-generated).
3. **The Fourier spectrum.** It shows the quantity our FFT features average into rings.
4. **The CNN's Grad-CAM.** It shows where the CNN looked for the class it predicted.
5. **B1 slider.** Switch on "recompress as JPEG" and move the quality from 100 to 30. Everything updates. A chart shows the SVM's and the CNN's P(AI) for this image at qualities 100, 90, …, 30.
6. **Final results tab.** The official test tables, the test JPEG curve and three Stage 8B failure figures.
7. **"Bonus B4 — validation-only experiment" tab.** The B4 validation curve and the B4 CNN's live answer for the same image.

## 2. Design decisions (likely viva questions)
- **Why 32 × 32? Say it out loud in the presentation.** Every CIFAKE image is 32 × 32, and all three models only accept that size. The CNN's first layer expects 32 × 32 × 3, and the SVM features were computed on 32 × 32 spectra. A 12-megapixel photo is therefore reduced to 1,024 pixels first. The models never see the detail a human sees. This is the honest limit of the reproduction, and the page shows it.
- **How is a big image reduced?**
  - First it is centre-cropped to a square. CIFAKE images are square, and stretching would distort shapes and frequencies.
  - Then it is shrunk with **BOX filtering, which is area averaging**: each output pixel is the mean of the input pixels it covers. This is the same idea as the down-sampling in our Stage 6 resize attack.
  - Area averaging is a low-pass filter. It prevents aliasing: fine detail that cannot fit into 32 pixels is averaged away, rather than folded back as fake low-frequency patterns.
  - Very large uploads are first pre-shrunk to 1,024 px, which makes no visible difference at 32 px. Uploads above 60 MP are refused with a message.
- **Other input cases (9.4):**
  - Phone photos are rotated using their EXIF orientation tag.
  - Transparent PNGs are placed on **white**. Transparency has no meaning for the models, and white is the usual background a viewer would see.
  - Grayscale images are copied into R, G and B. The page then warns that the models were trained on colour images.
  - 16-bit images are scaled to 8 bits, and palette images are converted to RGB.
  - Every step that changed the image is listed under "What was done to the upload". The visitor always knows what the models received.
- **Threshold 0.5 and confidence.**
  - The verdict is "AI-generated" when P(AI) ≥ 0.5. This is the same rule behind every accuracy in the report.
  - "Confidence" is the probability of the predicted class: P(AI) or 1 − P(AI).
  - For the SVM this probability comes from Platt scaling (Stage 5A). For the CNN it is the sigmoid of its output. In both cases it is a model score, not a calibrated guarantee.
- **Why the B1 slider recompresses the 32 × 32 image, not the original upload.** Our robustness test (Stage 6) applies JPEG to the 32 × 32 images. The slider calls the **same function**, `src.attacks.jpeg` (Pillow, 4:2:0 chroma). The demo therefore shows live, on one image, exactly the experiment behind the report's JPEG curve. The note under the result gives the brightness PSNR, which shows how much the pixels changed.
- **Why the extra quality chart.** One slider position shows one number. The chart shows the whole curve for this image at once, which makes the B1 effect visible in a few seconds during the talk. Colours and markers match every robustness figure (SVM blue circles, CNN green triangles).
- **Grad-CAM is CNN-only.** The baseline and the SVM have no convolutional feature maps. The map uses the Stage 7 class unchanged, including the receptive-field-aligned up-sampling from P3-1.
- **The final results are read, never typed.**
  - The tab builds its tables from `results/test_results.csv` and `results/test_robustness.csv`, with the same rounding as `results/tables.md`.
  - A test (`test_final_results_match_tables_md`) checks that every cell equals Tables 1–2 of `tables.md`.
  - The figures are the stored PNG files.
- **B4 is separate.** B4 was never evaluated on the test set, so it may not appear in the Core list or in the final table. It has its own tab, labelled exactly "Bonus B4 — validation-only experiment".
- **Models are checked.** Every weight file is refused if its SHA-256 differs from the hash recorded in `results/`. This is done by the same loaders used since Stage 5A and 5B. If the B4 file is missing, the Core demo still runs and the B4 tab says why.
- **Test set.**
  - The demo never opens a CIFAKE test image.
  - The example gallery uses six **validation** images, three real and three AI-generated, chosen with fixed seed 9. The models never trained on them. The code refuses any example path outside `train/`.
  - The Stage 8B failure figures are result files that already exist. They are not new test evaluations.

## 3. What to expect when you try it (say this before someone else finds it)
- **Real photos from a phone or the web may be called "AI-generated", and vice versa.** The models learned CIFAKE's two sources: CIFAR-10 photos versus Stable Diffusion 1.4 images, all saved as JPEG Q75. Bonus B3 showed that accuracy drops to chance on most other generators. The demo is a window into *this* detector, not a general AI-image detector.
- **Moving the slider to Q30–Q50 usually pushes real images towards "AI-generated".** Stage 8B found that strong JPEG mainly creates REAL→FAKE errors, most likely because the 8×8 blocking adds high-frequency energy, which the models associate with FAKE. Expect to see this live.
- **Blurry or small uploads tend to be called "Real".** Low-pass filtering removes the high-frequency trace (Stage 6: resize and blur turn FAKE into REAL).
- **Done-criterion check for 9.3:** on an AI-generated validation example, the CNN and SVM confidences must visibly change between Q100 and Q30. Record the two numbers in the log.

## 4. Running it
See README "Run the demo".
- Use a fresh **CPU** runtime: run the 00_start cell, then `!python app.py`, then open the gradio.live link.
- The link expires after 72 h, so relaunch about one hour before the presentation.
- If Colab disconnects, run the two cells again. The link will change.
