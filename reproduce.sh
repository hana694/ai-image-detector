#!/usr/bin/env bash
# Stage 10A: clean-clone reproduction of the whole project (details: src/reproduce.py).
#   bash reproduce.sh                      all stages + bonuses, output in /content/repro_10a (must be empty or ours)
#   bash reproduce.sh --core-only          skip the bonus experiments B4, B3, B5
#   bash reproduce.sh --out <folder>       another EMPTY output folder (e.g. in Drive, survives a disconnect)
#   bash reproduce.sh --kaggle             also download CIFAKE again from Kaggle and check it is the same data
# Needs: the 00_start cell (Drive mounted, pinned libraries) and a T4 GPU runtime.
# Never runs the Stage 8A test script and never evaluates the CIFAKE test images.
set -euo pipefail
cd "$(dirname "$0")"
python -m src.reproduce "$@"
