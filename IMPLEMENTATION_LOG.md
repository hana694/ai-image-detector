# Implementation log

Who wrote each component, the test that proves it, and every decision or deviation.
AI-assistant use is declared here (D24): code drafted with Claude, reviewed and run by the owner.

| Date | Stage | Component | Author | Test / evidence | Notes |
|---|---|---|---|---|---|
| | Setup | .gitignore, src/seeds.py, src/check_env.py, tools/pin_requirements.py, notebooks/00_start.ipynb | Hana (Claude-assisted) | `python -m src.seeds` fingerprint identical for both members; `python -m src.check_env` passes | |
| | 1 | src/data.py, src/data_stats.py, src/format_check.py, notebooks/01_data.ipynb | Hana (Claude-assisted) | tests/test_data.py | |

## Stage 1 records
- **1.1 Dataset zip:** `cifake.zip` in Drive `data/`, size ___ MB, SHA-256 `___` (printed by notebook cell 1.1). Kaggle dataset `birdy654/cifake-real-and-ai-generated-synthetic-images`; licence as shown on the Kaggle page: ___.
- **1.1b Folder tree:** ___ (paste the printed tree's top levels).
- **1.2 Counts:** train REAL ___ / FAKE ___, test REAL ___ / FAKE ___ (results/data_stats.csv).
- **1.5 File-format finding:** (paste the REAL/FAKE summary lines and the VERDICT from `python -m src.format_check`). Consequence for Stage 6: ___.

## Pin changes
(none yet)

## Actual hours
| Stage | Planned | Actual |
|---|---|---|
| Setup | 1.5 h | |
| 1 | 1.5 h | |
