#!/bin/sh
# Trains a king-bucketed network on a GPU machine, starting from the built-in one.
#
#   scripts/train.sh new.nnue 3 data/gen-*.bin     # output, hours, data files
#
# Needs Python with PyTorch and NumPy (scripts/setup.sh installs them in .venv). Saves new.nnue and a checkpoint every
# epoch and every half hour; running the same command again resumes.
set -e
cd "$(dirname "$0")/.."
OUT=${1:?usage: scripts/train.sh OUT HOURS DATA...}
HOURS=${2:?usage: scripts/train.sh OUT HOURS DATA...}
shift 2
FILES=$(echo "$@" | tr ' ' ',')
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
$PY kaggle/train_gpu.py --data "$FILES" --out "$OUT" --hidden 1024 --hours "$HOURS" \
  --init "${INIT:-nets/stardust.nnue}" ${HF_REPO:+--hf-repo "$HF_REPO"}
