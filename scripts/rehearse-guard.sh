#!/usr/bin/env bash
# The parts of scripts/train-three.sh that guard the money, tested in minutes on a free machine:
# the quick checks, three short trainings in a row, the spending limit, a failing check and the
# self-stop, on a pretend RunPod. Data comes from a few quick self-play games; the real download
# and conversion are rehearsed by scripts/rehearse-three.sh.
set -eu
ROOT=${ROOT:-/tmp/guard}
src=$(cd "$(dirname "$0")/.." && pwd)
SD=$src/target/release/stardust
mkdir -p "$ROOT/bin" "$ROOT/data"
for i in 1 2 3; do
  "$SD" gen-positions --out "$ROOT/data/s$i.bin" --games 400 --nodes 300 --threads 4 --seed $i
done
ls -la "$ROOT/data"
printf '#!/bin/sh\necho "STOP CALLED: $*" >> "$WORK/result.txt"\n' > "$ROOT/bin/runpodctl"
chmod +x "$ROOT/bin/runpodctl"
export PATH=$ROOT/bin:$PATH RUNPOD_POD_ID=pretend GRACE=0 ALLOW_CPU=1 DISK_PRICE=0 MIN_SHARDS=1 MENTOR=128 \
  EPOCH=100000 CHECK_EPOCH=20000 BATCH=1024 MENTOR_BATCH=64
place() { # a work folder with its data ready
  export WORK=$ROOT/$1
  mkdir -p "$WORK/shards" "$WORK/odd"
  cp "$ROOT"/data/s[12].bin "$WORK/shards/"; cp "$ROOT/data/s3.bin" "$WORK/odd/"
  ln -s "$src" "$WORK/Stardust"; touch "$WORK/data-ready"
}
want() { grep -q "$1" "$WORK/result.txt" && echo "OK: $1" || { echo "MISSING: $1"; cat "$WORK/result.txt"; tail -5 "$WORK"/out/*.log "$WORK"/checks/*/*.log; exit 1; }; }

place all
PRICE=0.34 HOURS=0.02 MAX_DOLLARS=8 bash "$src/scripts/train-three.sh"
for run in basic doubletake mentor; do want "check of $run passed"; want "^[0-9:]* $run: start"; ls "$WORK/out/$run.done"; done
want "all done; spent"; want "STOP CALLED: pod stop pretend"

place limit  # $1 a minute; $3 is reached after three minutes, the training wants two hours
echo 2 > "$WORK/hours"
start=$(date +%s)
PRICE=60 HOURS=2 MAX_DOLLARS=3 RUNS=basic timeout 1500 bash "$src/scripts/train-three.sh"
echo "limit test took $(($(date +%s) - start)) s"
want "STOPPED at the .3 limit"; want "STOP CALLED"; ls "$WORK/out/basic.done" 2>/dev/null && exit 1

place broken  # a training that cannot start must stop the machine before the long work
PRICE=0.34 HOURS=2 RUNS=mentor MENTOR_BATCH=nonsense bash "$src/scripts/train-three.sh"
want "STOPPED: the check of mentor failed"; want "STOP CALLED"

place shorter  # little money left: the hours shrink, equally
echo 600 > "$WORK/minutes"
PRICE=1 HOURS=6 MAX_DOLLARS=10.56 RUNS="basic doubletake" bash "$src/scripts/train-three.sh"
want "0\.0[1-3] h for each training"  # by how many minutes the checks took

place weights  # one training may get more hours than the others
PRICE=0.34 HOURS=0.01 MAX_DOLLARS=8 WEIGHTS="basic=2" RUNS="basic doubletake" bash "$src/scripts/train-three.sh"
want "training basic for 0.02 h"; want "training doubletake for 0.01 h"; want "all done"
echo "ALL GUARD TESTS PASSED"
