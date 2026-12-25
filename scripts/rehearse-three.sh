#!/usr/bin/env bash
# scripts/train-three.sh from start to end with tiny settings, on a machine that costs nothing.
set -x
export WORK=/tmp/three PRICE=0.45 HOURS=0.05 SPEED_HOURS=0.001 MONTHS=feb KEEP=64 MIN_SHARDS=1 \
  EPOCH=1000000 BATCH=2048 MENTOR_BATCH=128 MENTOR_MIN=1000000000000 \
  ALLOW_CPU=1 CHECK_EPOCH=200000 MAX_DOLLARS=100
OUT=${1:-/kaggle/working}
mkdir -p $WORK/odd && cd /tmp
curl -sSfL https://raw.githubusercontent.com/farilyaz/Stardust/lab/scripts/train-three.sh -o t.sh
ODD_SHARE=0 RUNS= bash t.sh  # an empty RUNS means all three, so this also trains without odd positions
rm -rf $WORK/out $WORK/mentor-width
head -c 3200000 "$(ls $WORK/shards/*.bin | tail -1)" > $WORK/odd/stray-test.bin
bash t.sh
bash t.sh  # must find everything done
# The spending limit, on a pretend RunPod: a training of 2 hours must end when $193 are reached
# (three minutes at $60 an hour), and the machine must stop itself.
two=/tmp/three-limit
mkdir -p $two/checks $two/bin
ln -s $WORK/shards $two/shards
ln -s $WORK/Stardust $two/Stardust
touch $two/data-ready
echo 190 > $two/minutes
echo 2 > $two/hours
printf '#!/bin/sh\necho "STOP CALLED: $*" >> %s/result.txt\n' $two > $two/bin/runpodctl
chmod +x $two/bin/runpodctl
PATH=$two/bin:$PATH RUNPOD_POD_ID=pretend GRACE=0 WORK=$two ODD_SHARE=0 RUNS=basic PRICE=60 DISK_PRICE=0 \
  MAX_DOLLARS=193 timeout 1200 bash t.sh
sed 's/^/limit test: /' $two/result.txt | tee -a $WORK/result.txt
tail -n 4 $WORK/out/*.log; ls -la $WORK/out
cp -r $WORK/result.txt $WORK/logs $WORK/out/*.log "$OUT"
