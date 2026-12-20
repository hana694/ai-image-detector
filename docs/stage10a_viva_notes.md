# Stage 10A — Reproducibility: what the code does and how to defend it

## What exists
- `reproduce.sh` is the one command (`bash reproduce.sh`). It calls `src/reproduce.py`, which holds all the logic.
- `notebooks/reproduce.ipynb` contains the same code inline, and the run is a single cell. `full_project.ipynb` has the same section.
- `tests/test_reproduce.py` (15 tests) covers the comparison rules, the wipe, the clean clone, the output-folder rules, the 8A hash check, and a static check that no step calls the 8A test script.
- `results/reproduction_10a.md` is the report the run writes: the verdict plus one row per file.
- The README is rewritten (10A.3). It covers what the project is, how to run it in Colab, the results table, reproduction, the demo, the split hashes, the citation and the licences.
- `docs/demo_screenshots/` holds the backup screenshots that the Stage 9 → 10A gate asks for.

## 1. The question 10A answers
"If someone takes our repository and runs it from scratch, do they get our numbers?"

## 2. How the script avoids fooling itself (guide: "Avoid")
- **Clean clone.** `git clone` copies only *committed* files. A file that exists only in our Colab folder cannot help the run. The report records the exact commit.
- **Old outputs deleted.** The clone's `results/` folder is copied aside as the reference ("expected") and then **deleted**. The `data/splits/*.idx` files are deleted too. Weights and feature caches go to **new, empty** folders. Every number in the comparison was therefore computed during this run.
- **Real Drive weights never used or changed.** The retrained models are written to `/content/repro_10a/weights/`. Our frozen models in Drive `weights/` stay as they are, because the demo and the 8A run depend on them.
- **Each stage runs in its own Python process inside the clone.** The code that runs is exactly the committed code, nothing is left in memory from an earlier step, and every step starts with `set_seed(42)`, as the start cell did.

## 3. What is kept, and why that is not cheating
Some inputs are kept. Each one is checked, not trusted:

| Kept | Why | How it is checked |
|---|---|---|
| Stage 8A test outputs (test CSVs, predictions, `tables.md`, 4 test figures, lock) | The test set is evaluated **once**, in 8A; re-running it would break our own rule | SHA-256 of every file against `TEST_SHA256SUMS.txt`, and the sums file against `TEST_RUN.lock` |
| Drive `results_8a/` bundles | Same reason | Same hash list |
| Hand-written `*_findings.md` | They are our paragraphs, not computed outputs | Labelled PROSE in the report |
| Bonus B3 slice description | The external images are input data, like the CIFAKE zip | B3 reloads the slice and checks its content hash |
| The CIFAKE zip | The data, not a result | SHA-256 = the Stage 1 value. `--kaggle` downloads it again and checks every file inside: same names, sizes and CRC-32. |

**Reproducing the test numbers without touching the test set.** The guide says to do this by hashing the saved 8A outputs and rebuilding the tables and figures from them. The script copies the saved test CSVs into a separate folder (`rebuild_8a/`) and regenerates `tables.md` and the 4 test figures there with the 8A report code. It then compares their SHA-256 with the 8A record.

**Important detail.** `tables.md` also has a "Validation acc." column, and the rebuild takes it from the *re-run* validation results. If retraining reproduces validation exactly, the rebuilt `tables.md` is byte-identical to the one hashed in 8A. That one comparison links the test tables to the reproduced validation numbers.

## 4. How files are compared
- **CSV / JSON:** value by value, so `0.5` equals `0.50`.
  - **EXACT** means every value is identical.
  - **CLOSE** means every number is within 0.002 + 0.2% of the old one; for accuracy, that is within 0.2 points.
  - **DIFFERENT** means anything else.
  - JSON keys that only record *when*, *where* or *which file hash* (time, device, sha256) are listed but not judged. A retrained model file can differ in bytes while making identical predictions, so the file hash is reported separately as "bit-identical: yes/no".
- **Text / Markdown:** line by line.
- **Figures:** by pixels. "REDRAWN" means the figure was regenerated from CLOSE numbers.
- **Verdict:** REPRODUCED if no file is DIFFERENT or MISSING and every check passes.

**Why allow CLOSE at all?** GPU training can be non-deterministic. We already switch on cuDNN's deterministic mode and `torch.use_deterministic_algorithms`, and we use fixed seeds and a fixed data order, so we expect EXACT. Different driver or library builds on a new Colab machine could still change the last digits of a CNN weight, though. CLOSE makes such cases visible and honest instead of hiding them. The SVM, the features and the split run on the CPU and should be EXACT.

## 5. Already verified before the Colab run (local smoke test)
- I ran the first stages on a **mock dataset** of 120,000 random JPEGs with the *real CIFAKE file names*.
- Stage 2 produced **exactly the frozen split hashes** (`449802414daf…`, `b378a37add35…`, `e98e00e5a721…`) from the file names alone. This shows the split depends only on the names and seed 42, as designed.
- The mock run also exercised the clone, wipe, data check, per-step processes, resume and report. The mock images are random, so their *feature values* say nothing; only the plumbing was tested.

## 6. Likely viva questions
- **"Why not just re-run the notebooks?"** A person re-running notebooks reuses whatever is on disk. The script starts from nothing, compares mechanically and writes a verdict.
- **"You didn't re-run the test set. How is that reproducible?"** The test set was evaluated once, by design (pre-registered rule). The saved test outputs are hash-locked, the tables and figures are regenerated from them, and the models that produced them are retrained and give the same validation numbers. Re-running the test set would turn it into a development set.
- **"What would make it fail?"** Any of these: a changed split, a changed zip, a modified 8A file, a stage that depends on a file that is not committed, or a number that does not reproduce. The report names the exact file and cell.

## 7. Our actual result
(Filled in after the Colab run: verdict, counts per status, any CLOSE files and their largest difference, durations.)
