#!/usr/bin/env bash
# Train Nova (SDNNUE05) on Leela data while converting it: converters keep adding
# finished shards to $WORK/shards, and the trainer (--watch) samples from all of them.
#
#   WORK=/data/nova HOURS=8.5 CONVERTERS=2 KEEP=8 THREADS=0 \
#     MONTHS="feb mar" scripts/nova-overnight.sh
#
# Run from a built Stardust checkout (target/release/stardust and
# tools/binpack-text/target/release/binpack-text). Leela data is ODbL: credit the
# Leela Chess Zero project if converted files are ever published.
set -u
REPO=${REPO:-xushawn/test80-bt4-relabel}
WORK=${WORK:-$PWD/nova-work}
HOURS=${HOURS:-8}
CONVERTERS=${CONVERTERS:-1}
KEEP=${KEEP:-8}
THREADS=${THREADS:-0}
SCALE=${SCALE:-0}
MIN_FREE_GB=${MIN_FREE_GB:-6}
LR=${LR:-0.0005}
BATCH=${BATCH:-16384}
EPOCH=${EPOCH:-50000000}
MONTHS=${MONTHS:-"feb"}
SD=$PWD/target/release/stardust
BT=$PWD/tools/binpack-text/target/release/binpack-text
OUT=${OUT:-$WORK/nova-1024.nnue}
mkdir -p "$WORK/shards" "$WORK/raw" "$WORK/logs"
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$WORK/logs/run.txt"; }

file_for() {
  case $1 in
    jan) echo test80-2024-01-jan-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack ;;
    feb) echo test80-2024-02-feb-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack ;;
    mar) echo test80-2024-03-mar-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack ;;
    apr) echo test80-2024-04-apr-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack ;;
    may) echo test80-2024-05-may-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack ;;
    jun) echo test80-2024-06-jun-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack ;;
  esac
}
free_gb() { df -Pk "$WORK" | awk 'NR==2 {print int($4 / 1048576)}'; }
fetch() { # month -> local path
  local f; f=$(file_for "$1")
  [ -s "$WORK/raw/$f" ] || curl -sSfL --retry 8 --retry-all-errors --retry-delay 20 -C - -o "$WORK/raw/$f.part" \
    "https://huggingface.co/datasets/$REPO/resolve/main/$f" && mv "$WORK/raw/$f.part" "$WORK/raw/$f" 2>/dev/null
  echo "$WORK/raw/$f"
}

months=($MONTHS)
log "nova overnight: months ${months[*]}, $CONVERTERS converters, keep 1 in $KEEP, $HOURS h, free $(free_gb) GB"
first=$(fetch "${months[0]}")
log "downloaded $(du -h "$first" | cut -f1) $first"

# The score scale: the installed network's loss is lowest where Leela's units match ours.
if [ "$SCALE" = 0 ]; then
  best=""; for s in 300 400 500 600 700 850 1000; do
    ( "$BT" "$first" --scale $s --keep 64 --limit 300000 2>/dev/null \
        | "$SD" convert --data - --out "$WORK/cal-$s.bin" >/dev/null
      "$SD" nnue-loss --net nets/stardust.nnue --data "$WORK/cal-$s.bin" --count 150000 --threads 1 \
        | grep -oE "loss [0-9.]+" | awk -v s=$s '{print s, $2}' > "$WORK/cal-$s.txt" ) &
  done; wait
  cat "$WORK"/cal-*.txt | tee -a "$WORK/logs/run.txt"
  SCALE=$(sort -k2 -g "$WORK"/cal-*.txt | head -1 | cut -d' ' -f1)
  rm -f "$WORK"/cal-*
fi
log "scale $SCALE"

# One converter per slot, each taking months in turn; shards appear only when complete.
convert_month() { # month seed
  local m=$1 seed=$2 path
  path=$(fetch "$m") || { log "download failed: $m"; return; }
  log "converting $m"
  "$BT" "$path" --keep "$KEEP" --scale "$SCALE" --seed "$seed" 2>>"$WORK/logs/bt-$m.txt" \
    | python3 -c '
import os, shutil, subprocess, sys
sd, prefix, work, min_free, lines = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
k = 0
while True:
    if shutil.disk_usage(work).free < min_free * 2**30:
        print("disk nearly full: shard writer stops", file=sys.stderr); break
    tmp, done = f"{prefix}{k:04d}.tmp", f"{prefix}{k:04d}.bin"
    p = subprocess.Popen([sd, "convert", "--data", "-", "--out", tmp], stdin=subprocess.PIPE,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    n = 0
    for line in sys.stdin.buffer:
        p.stdin.write(line); n += 1
        if n == lines: break
    p.stdin.close(); p.wait()
    if n == 0: os.remove(tmp); break
    os.replace(tmp, done); k += 1
    if n < lines: break
' "$SD" "$WORK/shards/$m-" "$WORK" "$MIN_FREE_GB" "${SHARD_LINES:-8000000}" 2>>"$WORK/logs/bt-$m.txt"
  rm -f "$path"
  log "finished $m: $(ls "$WORK"/shards/$m-*.bin 2>/dev/null | wc -l) shards, free $(free_gb) GB"
}
for ((c = 0; c < CONVERTERS; c++)); do
  ( for ((i = c; i < ${#months[@]}; i += CONVERTERS)); do
      [ "$(free_gb)" -lt "$MIN_FREE_GB" ] && { log "disk nearly full: converter $c stops"; break; }
      convert_month "${months[$i]}" $((i + 1))
    done ) &
done

# PREPARE=1: only the data, for runs that must all see the same shards from the start.
if [ -n "${PREPARE:-}" ]; then
  wait
  log "data ready: $(ls "$WORK"/shards/*.bin 2>/dev/null | wc -l) shards, scale $SCALE"
  exit 0
fi

# ARCH=nova (default): a Nova INIT continues it; an SDNNUE03 INIT gives only the first layer.
# ARCH=v3: the fast SDNNUE03 network, continued in full from INIT.
# ARCH=doubletake: the second look of DOUBLETAKE.md over INIT; FREEZE=1 leaves INIT itself untouched.
log "training ${ARCH:-nova}"
python3 kaggle/train_gpu.py --arch "${ARCH:-nova}" --hidden 1024 --init "${INIT:-nets/stardust.nnue}" \
  --watch "$WORK/shards/*.bin" --epoch-positions "$EPOCH" --hours "$HOURS" \
  --lr "$LR" --batch "$BATCH" --patience 1000 --threads "$THREADS" --out "$OUT" ${THREATS:+--threats} ${HARD:+--hard "$HARD"} ${FREEZE:+--freeze} \
  ${EXTRA:+--extra "$EXTRA" --extra-share "${EXTRA_SHARE:-0.25}"} \
  2>&1 | tee -a "$WORK/logs/train.txt"
log "training done: $(ls -la "$OUT" 2>&1)"
"$SD" nnue-loss --net "$OUT" --data "$(ls "$WORK"/shards/*.bin | head -1)" --count 200000 --threads 2 \
  | tee -a "$WORK/logs/run.txt"
kill $(jobs -p) 2>/dev/null
log "all done"
