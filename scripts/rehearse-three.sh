#!/usr/bin/env bash
# scripts/train-three.sh from start to end with tiny settings, on a machine that costs nothing.
set -x
export WORK=/tmp/three PRICE=0.45 HOURS=0.05 SPEED_HOURS=0.001 MONTHS=feb KEEP=64 MIN_SHARDS=1 \
  EPOCH=1000000 BATCH=2048 MENTOR_BATCH=128 MENTOR_MIN=1000000000000
OUT=${1:-/kaggle/working}
mkdir -p $WORK/odd && cd /tmp
curl -sSfL https://raw.githubusercontent.com/farilyaz/Stardust/lab/scripts/train-three.sh -o t.sh
ODD_SHARE=0 RUNS= bash t.sh  # an empty RUNS means all three, so this also trains without odd positions
rm -rf $WORK/out $WORK/mentor-width
head -c 3200000 "$(ls $WORK/shards/*.bin | tail -1)" > $WORK/odd/stray-test.bin
bash t.sh
bash t.sh  # must find everything done
tail -n 4 $WORK/out/*.log; ls -la $WORK/out
cp -r $WORK/result.txt $WORK/logs $WORK/out/*.log "$OUT"
