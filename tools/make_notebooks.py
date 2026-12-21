"""Generate the stage notebooks (notebooks/NN_*.ipynb) and notebooks/full_project.ipynb with
every line of project code INLINE, generated from src/ (so notebooks never drift from tested code).

Usage (repo root):  python tools/make_notebooks.py . notebooks
To add a stage: add a block('sN') with add("src/...") module cells + run cells, add its
DEP_MODULES (earlier-stage modules it needs), TITLES and FILES entries, append it to the
stage loop and to the `full` list. Rename clashing names with add(rel, [("old", "new")]).
Modules are cut at their `if __name__ == "__main__":` line; `from src...` imports are removed.
"""
import ast, json, re, sys
from pathlib import Path

REPO_SRC = Path(sys.argv[1])          # repo root with src/
OUT_DIR = Path(sys.argv[2])

def module_parts(rel, renames=()):
    text = (REPO_SRC / rel).read_text()
    tree = ast.parse(text)
    doc = ast.get_docstring(tree) or ""
    lines = text.splitlines()
    # drop the module docstring lines
    first = tree.body[0]
    if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) and isinstance(first.value.value, str):
        lines = lines[first.end_lineno:]
    out = []
    skipping = False                      # inside a multi-line "from src... import (...)"
    for ln in lines:
        if skipping:
            skipping = ")" not in ln
            continue
        if ln.startswith('if __name__ == "__main__":'):
            break
        if ln.startswith("from src.") or ln.startswith("import src"):
            skipping = "(" in ln and ")" not in ln
            continue
        if ln.strip().startswith("matplotlib.use("):
            continue
        out.append(ln)
    code = "\n".join(out).strip("\n")
    code = code.replace("Path(__file__).resolve().parents[2]", "REPO")
    code = code.replace("Path(__file__).resolve().parent.parent", "REPO")
    code = code.replace("REPO = REPO\n", "")
    for a, b in renames:
        code = re.sub(rf"\b{a}\b", b, code)
    assert "__file__" not in code, rel
    return doc, code

def md_doc(rel, doc):
    return f"### `{rel}`\n\n" + "\n".join("    " + l if l.startswith(("  ", "\t")) else l for l in doc.splitlines())

def cells_for(rel, renames=()):
    doc, code = module_parts(rel, renames)
    return [("markdown", md_doc(rel, doc)), ("code", f"# ===== {rel} =====\n" + code)]

START_TOP = r'''
# Mount Drive, get the repo (for requirements.txt, frozen split files, README, HYPOTHESIS, results),
# install pinned libraries. All project CODE is defined in this notebook, not imported from src/.
from google.colab import drive, userdata
drive.mount('/content/drive')
import os
SHARED = '/content/drive/MyDrive/ai-image-detector-shared'
REPO_DIR = '/content/ai-image-detector'
token = userdata.get('GITHUB_TOKEN')
if not os.path.exists(REPO_DIR):
    !git clone -q https://{token}@github.com/hana694/ai-image-detector.git {REPO_DIR}
%cd {REPO_DIR}
!git pull -q
!pip install -q -r requirements.txt
!test -d /content/data/cifake || (mkdir -p /content/data && unzip -q {SHARED}/data/cifake.zip -d /content/data/cifake)
'''
COMMON = '''
from pathlib import Path
from IPython.display import Image as Show, Markdown, display
REPO = Path('/content/ai-image-detector')   # results/, data/splits/, README.md live here
'''


def nb(cells):
    out = []
    for c in cells:
        kind, s = c[0], c[1]
        cell = {"cell_type": kind, "metadata": {}, "source": s.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if c[2]: cell["metadata"]["tags"] = ["colab"]
        out.append(cell)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}

BLOCKS = {}
C = None
md = lambda s: C.append(("markdown", s.strip("\n")))
code = lambda s, colab=False: C.append(("code", s.strip("\n"), colab))
def add(rel, renames=()):
    for kind, s in cells_for(rel, renames):
        C.append((kind, s) if kind == "markdown" else (kind, s, False))
def block(name):
    global C
    C = BLOCKS.setdefault(name, [])
block('setup')
md("## Setup")
code(START_TOP, colab=True)
code(COMMON)
add("src/seeds.py")
add("src/check_env.py", [("main", "check_env_main")])
code("check_env_main()        # stops nothing by itself; prints a mismatch list if any pin differs\nset_seed(42)\nprint('seed fingerprint:', fingerprint())\nimport torch; print('GPU available:', torch.cuda.is_available())")


block('s1')
md("---\n## Stage 1 — Data acquisition and verification")
add("src/data.py")
code(r'''
# 1.1 Download CIFAKE once with the Kaggle API (token from Colab Secrets) and keep the zip in Drive
import shutil, hashlib
from google.colab import userdata
ZIP_DRIVE = Path(SHARED) / 'data' / 'cifake.zip'
SLUG = 'birdy654/cifake-real-and-ai-generated-synthetic-images'
if not ZIP_DRIVE.exists():
    os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN')   # never printed
    !kaggle datasets download -d {SLUG} -p /content/data
    downloaded = sorted(Path('/content/data').glob('*.zip'))
    assert len(downloaded) == 1, f'expected one zip, found {downloaded}'
    ZIP_DRIVE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(downloaded[0], ZIP_DRIVE)
if not Path('/content/data/cifake').exists():
    !mkdir -p /content/data/cifake && unzip -q {ZIP_DRIVE} -d /content/data/cifake
h = hashlib.sha256()
with open(ZIP_DRIVE, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
        h.update(chunk)
print('cifake.zip SHA-256:', h.hexdigest())
''', colab=True)
code(r'''
# 1.1b Directory tree (check folder names, do not assume them)
for dirpath, dirnames, filenames in sorted(os.walk(DATA_ROOT)):
    depth = Path(dirpath).relative_to(DATA_ROOT).parts
    if len(depth) <= 3:
        exts = sorted({Path(f).suffix.lower() for f in filenames})
        print('  ' * len(depth) + (Path(dirpath).name or str(DATA_ROOT)) + '/', f'{len(filenames)} files {exts}' if filenames else '')
''')
add("src/data_stats.py")
code("# 1.2 + 1.4 run\nok = write_counts()\nwrite_grid()\nprint('ALL COUNTS MATCH' if ok else 'COUNT MISMATCH')\ndisplay(Show(str(RESULTS / 'fig_samples.png')))")
code("# 1.3 loader check (train only)\nimg, label, path = next(iter_split('train'))\nprint(img.shape, img.dtype, 'label =', label, '(0=real, 1=fake)', path)")
add("src/format_check.py", [("main", "format_check_main")])
code("# 1.5 run (100 REAL + 100 FAKE train files)\nformat_check_main()")


block('s2')
md("---\n## Stage 2 — Splits and pre-registration")
add("src/split.py", [("main", "split_main")])
code("""# 2.1-2.3 run once only; afterwards the frozen files are verified, never regenerated
if not all((SPLIT_DIR / f'{n}.idx').exists() for n in SPLIT_NAMES):
    split_main()
else:
    print('Split already frozen - not regenerating.')
for n in SPLIT_NAMES:
    items = read_idx(n)
    print(f"{n:5s} {len(items):>6d} images, REAL {sum(l == 0 for _, l in items)}, sha256 {sha256_file(SPLIT_DIR / f'{n}.idx')}")""")
code("""# 2.4 the guide's check: no image appears in two splits
sets = {n: {p for p, _ in read_idx(n)} for n in SPLIT_NAMES}
assert not (sets['train'] & sets['val']) and not (sets['train'] & sets['test']) and not (sets['val'] & sets['test'])
print('OK: no image appears in two splits')""")
code("# 2.5 pre-registration (committed before any result)\ndisplay(Markdown((REPO / 'HYPOTHESIS.md').read_text()))")


block('s3')
md("---\n## Stage 3 — Preprocessing and feature extraction")
add("src/preprocess.py")
add("src/features/fft.py")
add("src/features/residual.py", [("FEATURE_NAMES", "RES_NAMES")])
add("src/features/texture.py", [("FEATURE_NAMES", "GLCM_NAMES")])
add("src/features/build.py")
code("""# 3.7 the guide's unit checks
t = np.arange(32) / 32
for k in (2, 4, 8, 12):
    sine = np.tile(np.sin(2 * np.pi * k * t), (32, 1))
    assert int(np.argmax(radial_profile(log_spectrum(sine)))) == k
assert np.allclose(noise_residual(np.full((32, 32), 0.37, dtype=np.float32)), 0)
try:
    build_cache('test', Path('/tmp/should_not_exist'))
    raise AssertionError('test split was cached!')
except PermissionError:
    pass
print('OK: sine peaks at its frequency, constant image has zero residual, test split refused')""")
code("""# 3.6 build the train/val caches (about 7 min on CPU; skipped if they exist)
CACHE = Path(SHARED) / 'cache' / 'features'
for s in CACHEABLE:
    if not (CACHE / f'{s}.npy').exists():
        build_cache(s, CACHE)
X, y, names = load_cache('train', CACHE)
print(X.shape, 'all finite:', np.isfinite(X).all())
for i in [1, 8, 15, 17, 19]:
    print(f'{names[i]:18s} REAL {X[y==0, i].mean():8.4f}   FAKE {X[y==1, i].mean():8.4f}')""")


block('s4')
md("---\n## Stage 4 — Frequency analysis (train only)")
add("src/analysis/frequency.py", [("main", "frequency_main")])
code("""# 4.1-4.4 run, then keep the committed final findings (the run rewrites a draft)
frequency_main()
!git checkout results/frequency_findings.md
for f in ['fig_mean_spectrum', 'fig_spectrum_diff', 'fig_radial',
          'fig_residual_mean_spectrum', 'fig_residual_spectrum_diff', 'fig_residual_radial']:
    display(Show(str(RESULTS / f'{f}.png')))
display(Markdown((RESULTS / 'frequency_findings.md').read_text()))""", colab=True)


block('s5')
md("---\n## Stage 5A — Baseline and classical detector (train/val only)")
add("src/eval/metrics.py")
add("src/models/common.py")
add("src/models/baseline.py")
add("src/models/classical.py")
add("src/models/train.py", [("main", "train_main")])
code("""# 5A.1-5A.6 run: SVM grid, ablation, baseline grid, val_results.csv, save to Drive (about 10-25 min on CPU).
# If the models were already trained and saved, they are only reloaded (hash-checked) instead of retrained.
# To retrain on purpose: set RETRAIN = True.
CACHE = Path(SHARED) / 'cache' / 'features'
WEIGHTS = Path(SHARED) / 'weights'
RETRAIN = not ((RESULTS / MANIFEST).exists() and (WEIGHTS / SVM_FILE).exists() and (WEIGHTS / BASELINE_FILE).exists())
if RETRAIN:
    train_main(CACHE, WEIGHTS)
else:
    det_base, det_svm = load_detectors(WEIGHTS)
    print('Saved models found and SHA-256 verified:', det_base.name, '|', det_svm.name, '(not retrained)')""")
code("""# Result tables
import pandas as pd
for name in ['svm_grid', 'feature_ablation', 'baseline_grid', 'val_results']:
    print(f'\\n=== results/{name}.csv ===')
    print(pd.read_csv(RESULTS / f'{name}.csv').to_string(index=False))""")


block('s6')
md("---\n## Stage 6 — Robustness engine (validation only)")
add("src/attacks.py")
add("src/eval/robustness.py", [("main", "robustness_main")])
code("""# 6.1-6.5 + 6.6 run: every attack on all 10,000 val images, the 2 Stage 5A detectors + the reference CNN
# (Stage 6.6; about 10-15 min, mostly the SVM features on CPU)
robustness_main(Path(SHARED) / 'weights')
for f in ['fig_jpeg_curve', 'fig_robustness_resize', 'fig_robustness_blur', 'fig_robustness_noise']:
    display(Show(str(RESULTS / f'{f}.png')))""")
md("### Stage 6.6 — the 3 CNN seeds for the hypothesis (agreed with Hana, P2-1 Q8)\nSame runner and attacks; separate file `results/val_robustness_cnn_seeds.csv`, so the figures keep 3 models.")
code("""# 6.6 run: cnn_seed0/1/2 through the runner, clean->Q50 drops, hypothesis preview on validation (a few min on a T4)
seed_drops_main(Path(SHARED) / 'weights')
import pandas as pd
d = pd.read_csv(RESULTS / 'val_robustness_cnn_seeds.csv')
print(d.pivot(index='attack', columns='model', values='accuracy').loc[[a.name for a in all_attacks()]].to_string())""")


block('s5b')
md("---\n## Stage 5B — Reproduce the CIFAKE CNN (train/val only, T4 GPU)\n\nThe network behind the paper's 92.98%: 2 convolutional layers of 128 filters, no hidden dense layer. Settings and which ones the paper leaves unstated: `docs/paper_settings.md`.")
add("src/models/cnn.py")
add("src/train.py", [("main", "cnn_train_main")])
code("""# 5B.2 check: layer shapes and parameter count (no data needed)
model = CifakeCNN()
print(model)
x = to_input(torch.from_numpy(np.zeros((2, 32, 32, 3), dtype=np.uint8)))
print('input', tuple(x.shape), '-> features', tuple(model.features(x).shape), '-> logits', tuple(model(x).shape))
print('trainable parameters:', count_parameters(model))      # 155,777
print('GPU available:', torch.cuda.is_available(), '(Runtime -> Change runtime type -> T4 GPU for training)')""")
code("""# 5B.3-5B.4 run: 3 seeds, early stopping on validation loss, best weights + a checkpoint per epoch to Drive.
# After a Colab disconnect: run the start cells again, then this cell - every seed resumes from its last epoch,
# and a finished seed is not retrained.
cnn_train_main(SEEDS, Path(SHARED) / 'weights', RESULTS)""")
code("""# Result tables and training curves
import pandas as pd
print(pd.read_csv(RESULTS / 'cnn_val.csv').to_string(index=False))
print(json.dumps(json.loads((RESULTS / 'cnn_models.json').read_text())['seeds'], indent=1))
display(Show(str(RESULTS / 'fig_cnn_training.png')))""")


block('s7')
md("---\n## Stage 7 — Grad-CAM on the reference CNN (validation only)\n\nHand-written Grad-CAM with hooks on the last conv layer (13x13x128), gradients of the class LOGIT. Uses the reference checkpoint (seed 0, D10).")
add("src/explain/geometry.py", ())
add("src/explain/gradcam.py", [("main", "gradcam_main")])
code("""# 7.2-7.3 run: grid of 16/16/16 validation images, mean map per class, statistics (about 1 min on a T4)
gradcam_main(Path(SHARED) / 'weights', RESULTS)
import pandas as pd
print(pd.read_csv(RESULTS / 'gradcam_stats.csv').to_string(index=False))
display(Show(str(RESULTS / 'fig_gradcam.png')))
display(Show(str(RESULTS / 'fig_gradcam_mean.png')))""")
code("""# 7.4 findings (written after looking at the figures)
p = RESULTS / 'gradcam_findings.md'
display(Markdown(p.read_text()) if p.exists() else Markdown('*gradcam_findings.md not written yet*'))""")


block('s8a')
md("---\n## Stage 8A — Code freeze and THE single test run\n\nThe only code that opens the 20,000 test images. Order: (1) smoke test on validation (same code, writes `/content/smoke_8a/`, must reproduce the recorded validation numbers); (2) once, with Habiba present, on a T4 GPU and a clean git tree: the official run. It writes `results/` (CSVs, predictions, tables, figures, hashes) and Drive `results_8a/` (Grad-CAM + explanation bundles), then `TEST_RUN.lock`; a second run is refused. Never run the test cell \"just to check\".")
add("src/eval/test_report.py", [("plot_family", "plot_family_test")])
add("src/eval/test_run.py", [("main", "test_run_main")])
code("""# 8A smoke test on VALIDATION (same code path; ~15-20 min on a T4). Must end with 'smoke check ... OK' for all models.
test_run_main(split='val', check_git=False)
display(Markdown((SMOKE_DIR / 'results' / 'tables.md').read_text()))""")
code("""# 8A THE OFFICIAL TEST RUN - once only, T4 GPU, everything committed and pushed, Habiba present.
# Set RUN_OFFICIAL_TEST = True only for that single run; 'Run all' never starts it by accident.
RUN_OFFICIAL_TEST = False
if (RESULTS / LOCK).exists():
    print(f'{LOCK} exists: the official test run has already happened ->', json.loads((RESULTS / LOCK).read_text()))
elif RUN_OFFICIAL_TEST:
    test_run_main(split='test')
else:
    print('Official test run not started (RUN_OFFICIAL_TEST = False).')""")
code("""# 8A results, read from the saved files only (no model runs here)
p = RESULTS / 'tables.md'
if p.exists():
    display(Markdown(p.read_text()))
    for f in ['fig_jpeg_curve_test', 'fig_robustness_resize_test', 'fig_robustness_blur_test', 'fig_robustness_noise_test']:
        display(Show(str(RESULTS / f'{f}.png')))
    print((RESULTS / SUMS).read_text())
else:
    print('No test results yet.')""")


block('s8b')
md("---\n## Stage 8B — Failure analysis (from the saved 8A files only)\n\nNo model runs on the test set here: predictions, spectra, SVM features, baseline contribution maps and Grad-CAM maps are read from the Stage 8A files (hashes checked first). Training data is only the reference for 'typical REAL / FAKE'.")
add("src/analysis/failures.py", [("main", "failures_main"), ("MODELS", "FAIL_MODELS"), ("plot_categories", "plot_categories_8b")])
code("""# 8B.0 which CIFAR-10 category is which file-name suffix? 8 TRAINING images per suffix - look and confirm the names
category_check()
display(Show(str(RESULTS / 'fig_category_check.png')))""")
code("""# 8B.1-8B.4 run (CPU is fine, ~1-2 min): category error rates, cause groups, degraded counts, 20 examples per model, errors.md
g, summary = failures_main()
display(Markdown((RESULTS / 'errors.md').read_text()))
for f in ['fig_error_by_category', 'fig_baseline_weights'] + [f'fig_errors_{m}_{t}' for m in ('cnn', 'svm', 'baseline') for t in ('fake_called_real', 'real_called_fake')]:
    display(Show(str(RESULTS / f'{f}.png')))""")


block('b4')
md("---\n## Bonus B4 — JPEG-augmented training (validation-only experiment)\n\nRetrains the CNN (3 seeds, same settings as Stage 5B) and the SVM (same 20k subsample, frozen C/gamma) on JPEG copies with a random quality 50–100, then runs the Stage 6 runner on the **validation** images for the frozen Core models and the B4 models. Never touches the test set; models go to Drive `weights/bonus_b4/`, results to `results/bonus_b4/`. T4 GPU, ~30–40 min, resumable.")
add("src/bonus/b4_jpeg_aug.py", [("main", "b4_main")])
code("""# B4 smoke run (~3 min): 2,000 train / 1,000 val images, 2 epochs, writes to /tmp/b4_smoke only
b4_main(weights_dir=Path('/tmp/b4_smoke/weights') / B4_DIR, results_dir=Path('/tmp/b4_smoke/results') / B4_DIR,
        max_epochs=2, subset=(2000, 1000), svm_n=1000)""")
code("""# B4 real run on VALIDATION (T4 GPU, ~30-40 min; after a disconnect run this cell again - it resumes)
RERUN_B4 = False          # True only to repeat a finished B4 run (same seeds -> same models; ~10 min of evaluation)
if (B4_RESULTS / 'b4_models.json').exists() and not RERUN_B4:
    print('B4 has already run -> showing the saved results below (set RERUN_B4 = True to repeat it).')
else:
    rows_b4, summary_b4 = b4_main()""")
code("""# B4 result: THE plot + summary (read from the saved files)
display(Show(str(B4_RESULTS / 'fig_b4_jpeg_curve.png')))
display(Markdown((B4_RESULTS / 'b4_summary.md').read_text()))
p = B4_RESULTS / 'b4_findings.md'
display(Markdown(p.read_text()) if p.exists() else Markdown('*b4_findings.md not written yet*'))""")


block('b3')
md("---\n## Bonus B3 — Cross-generator test (external data; the CIFAKE test set is not used)\n\n2,500 images from Tiny-GenImage (validation part, pinned revision): 500 real ImageNet photos + 250 each from ADM, BigGAN, GLIDE, Midjourney, SD 1.4, SD 1.5, VQDM, Wukong. Every image goes through the same steps into CIFAKE's format (centre crop, 32×32 area resize, JPEG Q75 4:2:0). The frozen Core models are scored per generator; the FFT radial profile of each generator is compared with the CIFAKE trace. The converted slice is kept in Drive `external/bonus_b3/`. CPU is fine (~10 min incl. a 1.7 GB download).")
add("src/bonus/b3_cross_generator.py", [("main", "b3_main")])
code("""# B3 run (re-running reuses the frozen slice in Drive, after checking its content hash)
rows_b3, freq_b3 = b3_main()""")
code("""# B3 result: THE per-generator table + figures (read from the saved files)
display(Markdown((B3_RESULTS / 'b3_summary.md').read_text()))
for f in ['fig_b3_detection', 'fig_b3_radial_d']:
    display(Show(str(B3_RESULTS / f'{f}.png')))
p = B3_RESULTS / 'b3_findings.md'
display(Markdown(p.read_text()) if p.exists() else Markdown('*b3_findings.md not written yet*'))""")


block('b5')
md("---\n## Bonus B5 — Hybrid CNN with an FFT channel (validation-only experiment)\n\nThe reproduced CNN with a 4th input channel: the centred log spectrum of the grey image (the Stage 3 quantity, standardised per frequency with training statistics). Same training as Stage 5B (3 seeds, early stopping on validation loss); compared with the Core CNN seeds through the Stage 6 runner on the **validation** images. Never touches the test set; weights in Drive `weights/bonus_b5/`, results in `results/bonus_b5/`. T4 GPU, ~15–20 min, resumable.")
add("src/bonus/b5_hybrid_fft.py", [("main", "b5_main")])
code("""# B5 smoke run (~2 min): 2,000 train / 1,000 val images, 2 epochs, writes to /tmp/b5_smoke only
b5_main(weights_dir=Path('/tmp/b5_smoke/weights') / B5_DIR, results_dir=Path('/tmp/b5_smoke/results') / B5_DIR,
        max_epochs=2, subset=(2000, 1000))""")
code("""# B5 real run on VALIDATION (T4 GPU; after a disconnect run this cell again - it resumes)
RERUN_B5 = False
if (B5_RESULTS / 'b5_models.json').exists() and not RERUN_B5:
    print('B5 has already run -> showing the saved results below (set RERUN_B5 = True to repeat it).')
else:
    rows_b5, summary_b5 = b5_main()""")
code("""# B5 result: table + plot (read from the saved files)
display(Markdown((B5_RESULTS / 'b5_summary.md').read_text()))
display(Show(str(B5_RESULTS / 'fig_b5_jpeg_curve.png')))
p = B5_RESULTS / 'b5_findings.md'
display(Markdown(p.read_text()) if p.exists() else Markdown('*b5_findings.md not written yet*'))""")


block('s9')
md("---\n## Stage 9 — Demo (Gradio app, with B1: live JPEG-quality slider)\n\nUpload any image → it is reduced to **32 × 32** (the models' input size) → Real / AI-generated from the three frozen Core models (baseline, SVM, CNN reference seed) with confidence, the Fourier spectrum, the CNN's Grad-CAM, and the B1 JPEG slider (quality 100 → 30, re-encoded with the Stage 6 attack function). A *Final results* tab reads the official 8A files; the Bonus B4 model has its own tab, labelled validation-only. Models are loaded from Drive and SHA-256 checked. **CPU runtime is enough.** The CIFAKE test images are never opened (examples come from the validation split).")
add("src/demo/app.py", [("main", "demo_main")])
code("""# 9.1-9.6: load the frozen models (SHA-256 checked) and start the demo with a public link (valid 72 h).
# The cell keeps running while the demo is up; stop it with the square Stop button.
models_demo = DemoModels.load(DEMO_WEIGHTS, DEMO_RESULTS)
print('loaded:', [d.name for d in models_demo.core], '| B4:', 'yes' if models_demo.b4 is not None else models_demo.b4_note)
demo = build_demo(models_demo, DEMO_RESULTS, pick_demo_examples())
demo.launch(share=True, debug=True, allowed_paths=[str(DEMO_DATA)])""")


block('s10a')
md("---\n## Stage 10A — Clean-clone reproduction\n\nMakes a clean clone of the committed code into an empty folder, deletes its results, re-runs every stage on train/validation (1–7, 8B and the bonuses) into new, empty weight and cache folders, checks the Stage 8A test outputs against `results/TEST_SHA256SUMS.txt` (the test set is **not** evaluated again), rebuilds the 8A tables and figures from the saved files, and compares every regenerated file with the committed one → `results/reproduction_10a.md`. **T4 GPU**, about 2 hours; if the cell is interrupted, run it again: finished steps are skipped.")
add("src/reproduce.py", [("main", "reproduce_main")])
code("""# 10A: the whole reproduction in one call (same as `bash reproduce.sh`). Each step runs in its own process inside the clone.
CORE_ONLY = False        # True = skip the bonus experiments B4, B3, B5 (~1 hour less)
reproduce_main(['--core-only'] if CORE_ONLY else [])""")
code("""# 10A result
display(Markdown((REPO / 'results' / 'reproduction_10a.md').read_text()))""")


block('s10b')
md("---\n## Stage 10B/10C — Report numbers (final report)\n\nEvery number in the report is a LaTeX macro `\\RN{key}` generated here from the result files (`results/`, including the locked Stage 8A files, 8B, the bonuses and the 10A reproduction). Nothing is typed by hand; a missing key prints a red **??** in the PDF. Reads files only: no model is run and no image is opened. **CPU runtime is enough.**")
add("tools/report_numbers.py", [("main", "report_numbers_main"), ("RESULTS", "RN_RESULTS")])
code("""# 10B: regenerate report/numbers.tex + report/numbers_list.md, then check that every \\RN{key} used in the report exists
report_numbers_main()
import re
keys = {k for k, _, _ in collect()}
for tex in sorted(p.name for p in (REPO / 'report').glob('sec_*.tex')) + ['report.tex']:
    text = '\\n'.join(re.sub(r'(?<!\\\\)%.*', '', l) for l in (REPO / 'report' / tex).read_text().splitlines())
    used = set(re.findall(r'\\\\RN\\{([^}]*)\\}', text))
    print(f'{tex}: {len(used)} numbers used, missing: {sorted(used - keys) or "none"}')""")
code("""# 10B: the key numbers of the final sections (value + source file)
nums = {k: (v, s) for k, v, s in collect()}
for k in ['test@cnn@acc', 'test@cnn@gap', 'test@svm@acc', 'test@base@acc', 'hyp@test@svmdrop', 'hyp@test@cnnmean',
          'hyp@test@margin', 'hyp@test@cilo', 'hyp@test@cihi', 'hyp@test@verdict', 'err@foolsall@n', 'b4@cnn@b4@jpeg_q50@drop',
          'b3@cnn@sd15@auc', 'b5@hybrid@clean@acc', 'repro@verdict', 'repro@cnn@mean']:
    v, s = nums[k]
    print(f'{k:28s} {v.replace("{,}", ","):>16s}   {s}')""")


block('s12')
md("---\n## Stage 12 — Rehearsal, viva drills, submission\n\nNothing new is computed. `check_submission` ticks every item of the README *Submission checklist* that a program can check: key files, split hashes, git clean and pushed, the test suite, the Stage 8A lock and hashes, every report number, the demo weights' SHA-256, the slides, the paper citation, the viva notes and the README ticks. Reads files only; never opens a test image. Questions for the drills: `docs/viva_question_bank.md`; the record: `docs/stage12_viva_notes.md`. **CPU runtime is enough.**")
add("tools/check_submission.py", [("main", "check_submission_main"), ("REQUIRED_FILES", "SUBMISSION_FILES")])
code("""# 12.4: the submission check (pytest is run by the last section of this notebook, so it is skipped here)
check_submission_main(['--skip-pytest'])""")
code("""# 12.4 before signing off: unticked README boxes count as FAIL
check_submission_main(['--skip-pytest', '--final'])""")


block('tests')
md("---\n## Full test suite (the repository's tests/)")
code("!python -m pytest tests -q", colab=True)

# dependency modules = the module cells (markdown+code pairs) of earlier stages, without their run cells
DEP_MODULES = {
    "s1": [],
    "s2": [("src/data.py", ())],
    "s3": [("src/data.py", ()), ("src/split.py", [("main", "split_main")])],
    "s4": [("src/data.py", ()), ("src/split.py", [("main", "split_main")]), ("src/preprocess.py", ()),
           ("src/features/fft.py", ()), ("src/features/residual.py", [("FEATURE_NAMES", "RES_NAMES")])],
    "s5": [("src/data.py", ()), ("src/split.py", [("main", "split_main")]), ("src/preprocess.py", ()),
           ("src/features/fft.py", ()), ("src/features/residual.py", [("FEATURE_NAMES", "RES_NAMES")]),
           ("src/features/texture.py", [("FEATURE_NAMES", "GLCM_NAMES")]), ("src/features/build.py", ())],
    "s6": [("src/data.py", ()), ("src/split.py", [("main", "split_main")]), ("src/preprocess.py", ()),
           ("src/features/fft.py", ()), ("src/features/residual.py", [("FEATURE_NAMES", "RES_NAMES")]),
           ("src/features/texture.py", [("FEATURE_NAMES", "GLCM_NAMES")]), ("src/features/build.py", ()),
           ("src/eval/metrics.py", ()), ("src/models/common.py", ()), ("src/models/baseline.py", ()),
           ("src/models/classical.py", ()), ("src/models/train.py", [("main", "train_main")]),
           ("src/models/cnn.py", ())],
    "s5b": [("src/data.py", ()), ("src/split.py", [("main", "split_main")]), ("src/eval/metrics.py", ()),
            ("src/models/common.py", ())],
    "s7": [("src/data.py", ()), ("src/split.py", [("main", "split_main")]), ("src/eval/metrics.py", ()),
           ("src/models/common.py", ()), ("src/models/cnn.py", ())],
    "s8a": [("src/data.py", ()), ("src/split.py", [("main", "split_main")]), ("src/preprocess.py", ()),
            ("src/features/fft.py", ()), ("src/features/residual.py", [("FEATURE_NAMES", "RES_NAMES")]),
            ("src/features/texture.py", [("FEATURE_NAMES", "GLCM_NAMES")]), ("src/features/build.py", ()),
            ("src/eval/metrics.py", ()), ("src/models/common.py", ()), ("src/models/baseline.py", ()),
            ("src/models/classical.py", ()), ("src/models/train.py", [("main", "train_main")]),
            ("src/models/cnn.py", ()), ("src/attacks.py", ()), ("src/eval/robustness.py", [("main", "robustness_main")]),
            ("src/explain/geometry.py", ()), ("src/explain/gradcam.py", [("main", "gradcam_main")])],
    "s8b": [("src/data.py", ()), ("src/split.py", [("main", "split_main")]), ("src/preprocess.py", ()),
            ("src/features/fft.py", ()), ("src/features/residual.py", [("FEATURE_NAMES", "RES_NAMES")]),
            ("src/features/texture.py", [("FEATURE_NAMES", "GLCM_NAMES")]), ("src/features/build.py", ()),
            ("src/eval/metrics.py", ()), ("src/models/common.py", ()), ("src/models/baseline.py", ()),
            ("src/models/classical.py", ()), ("src/models/train.py", [("main", "train_main")])],
}
DEP_MODULES["b4"] = [("src/data.py", ()), ("src/split.py", [("main", "split_main")]), ("src/preprocess.py", ()),
      ("src/features/fft.py", ()), ("src/features/residual.py", [("FEATURE_NAMES", "RES_NAMES")]),
      ("src/features/texture.py", [("FEATURE_NAMES", "GLCM_NAMES")]), ("src/features/build.py", ()),
      ("src/eval/metrics.py", ()), ("src/models/common.py", ()), ("src/models/baseline.py", ()),
      ("src/models/classical.py", ()), ("src/models/train.py", [("main", "train_main")]),
      ("src/models/cnn.py", ()), ("src/train.py", [("main", "cnn_train_main")]), ("src/attacks.py", ()),
      ("src/eval/robustness.py", [("main", "robustness_main")])]
DEP_MODULES["b3"] = [("src/data.py", ()), ("src/split.py", [("main", "split_main")]), ("src/preprocess.py", ()),
      ("src/features/fft.py", ()), ("src/features/residual.py", [("FEATURE_NAMES", "RES_NAMES")]),
      ("src/features/texture.py", [("FEATURE_NAMES", "GLCM_NAMES")]), ("src/features/build.py", ()),
      ("src/eval/metrics.py", ()), ("src/models/common.py", ()), ("src/models/baseline.py", ()),
      ("src/models/classical.py", ()), ("src/models/train.py", [("main", "train_main")]),
      ("src/models/cnn.py", ()), ("src/train.py", [("main", "cnn_train_main")]),
      ("src/analysis/frequency.py", [("main", "frequency_main")])]
DEP_MODULES["b5"] = [("src/data.py", ()), ("src/split.py", [("main", "split_main")]), ("src/preprocess.py", ()),
      ("src/features/fft.py", ()), ("src/features/residual.py", [("FEATURE_NAMES", "RES_NAMES")]),
      ("src/features/texture.py", [("FEATURE_NAMES", "GLCM_NAMES")]), ("src/features/build.py", ()),
      ("src/eval/metrics.py", ()), ("src/models/common.py", ()), ("src/models/baseline.py", ()),
      ("src/models/classical.py", ()), ("src/models/train.py", [("main", "train_main")]),
      ("src/models/cnn.py", ()), ("src/train.py", [("main", "cnn_train_main")]), ("src/attacks.py", ()),
      ("src/eval/robustness.py", [("main", "robustness_main")])]
DEP_MODULES["s9"] = [("src/data.py", ()), ("src/split.py", [("main", "split_main")]), ("src/preprocess.py", ()),
      ("src/features/fft.py", ()), ("src/features/residual.py", [("FEATURE_NAMES", "RES_NAMES")]),
      ("src/features/texture.py", [("FEATURE_NAMES", "GLCM_NAMES")]), ("src/features/build.py", ()),
      ("src/eval/metrics.py", ()), ("src/models/common.py", ()), ("src/models/baseline.py", ()),
      ("src/models/classical.py", ()), ("src/models/train.py", [("main", "train_main")]),
      ("src/models/cnn.py", ()), ("src/attacks.py", ()), ("src/eval/robustness.py", [("main", "robustness_main")]),
      ("src/eval/test_report.py", [("plot_family", "plot_family_test")]),
      ("src/explain/geometry.py", ()), ("src/explain/gradcam.py", [("main", "gradcam_main")])]
DEP_MODULES["s10a"] = []
DEP_MODULES["s10b"] = []
DEP_MODULES["s12"] = [("tools/report_numbers.py", [("main", "report_numbers_main"), ("RESULTS", "RN_RESULTS")])]
TITLES = {"s1": "01 — Stage 1: Data acquisition and verification", "s2": "02 — Stage 2: Splits and pre-registration",
          "s3": "03 — Stage 3: Preprocessing and feature extraction", "s4": "04 — Stage 4: Frequency analysis",
          "s5": "05 — Stage 5A: Baseline and classical detector",
          "s6": "06 — Stage 6: Robustness engine",
          "s5b": "05b — Stage 5B: Reproduce the CIFAKE CNN", "s7": "07 — Stage 7: Grad-CAM explainability",
          "s8a": "08a — Stage 8A: Code freeze and the single test run",
          "s8b": "08b — Stage 8B: Failure analysis", "b4": "B4 — Bonus B4: JPEG-augmented training (validation only)",
          "b3": "B3 — Bonus B3: Cross-generator test (external data)",
          "b5": "B5 — Bonus B5: Hybrid CNN with an FFT channel (validation only)",
          "s9": "09 — Stage 9: Demo (Gradio app + B1 JPEG slider)",
          "s10a": "10A — Stage 10A: Clean-clone reproduction",
          "s10b": "10B/10C — Report numbers for the final report", "s12": "12 — Stage 12: Rehearsal, viva drills, submission check"}
FILES = {"s1": "01_data.ipynb", "s2": "02_splits.ipynb", "s3": "03_features.ipynb", "s4": "04_frequency.ipynb", "s5": "05_models.ipynb", "s6": "06_robustness.ipynb", "s5b": "05b_cnn.ipynb", "s7": "07_gradcam.ipynb", "s8a": "08a_test_run.ipynb", "s8b": "08b_failures.ipynb", "b4": "bonus_b4_jpeg_aug.ipynb", "b3": "bonus_b3_cross_generator.ipynb", "b5": "bonus_b5_hybrid_fft.ipynb", "s9": "09_demo.ipynb", "s10a": "reproduce.ipynb", "s10b": "10b_report_numbers.ipynb", "s12": "12_submission.ipynb"}
RULE = "**Test-set rule:** before Stage 8A test images are only counted and listed, never opened; no test features exist."
NOTE = ("All code is written out in this notebook (generated from the repository's `src/` files, so it is identical to them). "
        "Changes needed to fit modules into one notebook: `from src...` imports removed, `if __name__ == \"__main__\"` blocks replaced by explicit run cells, "
        "name clashes renamed (`RES_NAMES`, `GLCM_NAMES`, `*_main`). Run on a CPU runtime with Runtime → Run all; safe to re-run.")

def dep_cells(stage):
    out = []
    if DEP_MODULES[stage]:
        out.append(("markdown", "---\n## Code from earlier stages that this stage uses\n(Same code as in the earlier stage notebooks; included so this notebook runs on its own.)"))
        for rel, ren in DEP_MODULES[stage]:
            for kind, s in cells_for(rel, ren):
                out.append((kind, s) if kind == "markdown" else (kind, s, False))
    return out

for st in ["s1", "s2", "s3", "s4", "s5", "s6", "s5b", "s7", "s8a", "s8b", "b4", "b3", "b5", "s9", "s10a", "s10b", "s12"]:
    cells = [("markdown", f"# {TITLES[st]}\n\nCIFAKE real vs AI-generated image detection (DIP course project).\n\n{NOTE}\n\n{RULE}")]
    cells += BLOCKS["setup"] + dep_cells(st) + BLOCKS[st]
    (OUT_DIR / FILES[st]).write_text(json.dumps(nb(cells), indent=1))

# ---- full_project only: "Runtime -> Run all" must never retrain, start the demo server (it blocks), repeat the 8A
# smoke run or the 2-hour 10A reproduction. The stage notebooks keep the plain run cells.
RUN_ALL_GUARDS = {
    "cnn_train_main(SEEDS, Path(SHARED) / 'weights', RESULTS)":
        "RETRAIN_CNN = False      # True only to train the 3 seeds again (T4, ~1 h); Run all shows the saved results\n"
        "if (RESULTS / 'cnn_models.json').exists() and not RETRAIN_CNN:\n"
        "    print('5B has already run -> saved weights and results are used (set RETRAIN_CNN = True to repeat it).')\n"
        "else:\n"
        "    cnn_train_main(SEEDS, Path(SHARED) / 'weights', RESULTS)",
    "test_run_main(split='val', check_git=False)\ndisplay(Markdown((SMOKE_DIR / 'results' / 'tables.md').read_text()))":
        "RUN_SMOKE_8A = False     # True to repeat the smoke test (~15-20 min on a T4); it never touches the test set\n"
        "if RUN_SMOKE_8A:\n"
        "    test_run_main(split='val', check_git=False)\n"
        "    display(Markdown((SMOKE_DIR / 'results' / 'tables.md').read_text()))\n"
        "else:\n"
        "    print('8A smoke test skipped (it passed before the official run; set RUN_SMOKE_8A = True to repeat it).')",
    "demo = build_demo(models_demo, DEMO_RESULTS, pick_demo_examples())\ndemo.launch(share=True, debug=True, allowed_paths=[str(DEMO_DATA)])":
        "demo = build_demo(models_demo, DEMO_RESULTS, pick_demo_examples())\n"
        "RUN_DEMO = False         # True to start the demo here; the cell then keeps running until you press Stop\n"
        "if RUN_DEMO:\n"
        "    demo.launch(share=True, debug=True, allowed_paths=[str(DEMO_DATA)])\n"
        "else:\n"
        "    print('Demo built, not launched (set RUN_DEMO = True, or run !python app.py in a separate notebook).')",
    "reproduce_main(['--core-only'] if CORE_ONLY else [])":
        "RUN_10A = False          # True to repeat the full reproduction (T4, ~2 h); Run all shows the saved report below\n"
        "if RUN_10A:\n"
        "    reproduce_main(['--core-only'] if CORE_ONLY else [])\n"
        "else:\n"
        "    print('10A reproduction skipped -> the saved results/reproduction_10a.md is shown below.')",
}


def guard_for_run_all(cells):
    out, used = [], set()
    for c in cells:
        if c[0] == "code":
            s = c[1]
            for old, new in RUN_ALL_GUARDS.items():
                if old in s:
                    s = s.replace(old, new)
                    used.add(old)
            c = (c[0], s) + tuple(c[2:])
        out.append(c)
    assert used == set(RUN_ALL_GUARDS), set(RUN_ALL_GUARDS) - used
    return out


RESTORE_CELLS = [
    ("markdown", "---\n## Keep the committed results\n\nRe-running the stages above rewrites files in `results/` and `report/` (the same numbers when run on the same hardware; a CPU run can differ in the last digits, and the manifests record the device). The submitted results are the committed ones, so this cell lists what changed and then restores the committed versions. The locked Stage 8A test files are only read, never rewritten."),
    ("code", "!git status --short\n!git diff --stat -- results report data | tail -3\n!git checkout -- results report data\nprint('committed results restored; git status now:')\n!git status --short", False),
]

full = [("markdown", "# Real vs AI-generated image detection on CIFAKE — full project code\n\nDIP course project (Hana, Habiba). Reproduces Bird & Lotfi (IEEE Access 2024) and extends it with frequency features and a JPEG-robustness test.\n\n"
         "**This notebook contains every line of the project code**, stage by stage (so far: Setup, 1, 2, 3, 4, 5A, 5B, 6 incl. 6.6, 7, 8A, 8B, Bonus B4, Bonus B3, Bonus B5, 9 Demo, 10A Reproduction, 10B Report numbers, 12 Submission check; 5B comes before 6 because the robustness runner uses the CNN), each followed by the cells that run it.\n\n" + NOTE + "\n\n" + RULE)]
full += BLOCKS["setup"] + BLOCKS["s1"] + BLOCKS["s2"] + BLOCKS["s3"] + BLOCKS["s4"] + BLOCKS["s5"] + BLOCKS["s5b"] + BLOCKS["s6"] + BLOCKS["s7"] + BLOCKS["s8a"] + BLOCKS["s8b"] + BLOCKS["b4"] + BLOCKS["b3"] + BLOCKS["b5"] + BLOCKS["s9"] + BLOCKS["s10a"] + BLOCKS["s10b"] + RESTORE_CELLS + BLOCKS["s12"] + BLOCKS["tests"]
full = guard_for_run_all(full)
(OUT_DIR / "full_project.ipynb").write_text(json.dumps(nb(full), indent=1))
print({k: len(v) for k, v in BLOCKS.items()})
