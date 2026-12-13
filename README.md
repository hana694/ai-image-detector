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
